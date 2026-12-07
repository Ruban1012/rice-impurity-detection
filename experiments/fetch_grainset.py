"""Download a reproducible subset of published GrainSet rice images and masks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io
import json
import struct
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
import random
import hashlib
from collections import Counter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'data/source'
URL = 'https://ndownloader.figshare.com/files/40734476'
SIZE = 2619263190


def get_range(start, end):
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req, timeout=90) as response:
                if response.status != 206:
                    raise IOError('Server did not honor range request')
                data = response.read()
                if len(data) != end-start+1:
                    raise IOError('Incomplete range response')
                return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt+1)


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos = 0
    def seekable(self):
        return True
    def readable(self):
        return True
    def tell(self):
        return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos+offset if whence == 1 else SIZE+offset
        return self.pos
    def read(self, size=-1):
        size = min(SIZE-self.pos, size if size >= 0 else SIZE-self.pos)
        if size <= 0:
            return b''
        data = get_range(self.pos, self.pos+size-1)
        self.pos += len(data)
        return data


def inventory():
    SOURCE.mkdir(parents=True, exist_ok=True)
    target = SOURCE/'rice_zip_inventory.json'
    if target.exists():
        return json.loads(target.read_text())
    with zipfile.ZipFile(RemoteZip()) as archive:
        entries = [dict(name=i.filename, offset=i.header_offset, compressed=i.compress_size,
                        size=i.file_size, method=i.compress_type, crc=i.CRC) for i in archive.infolist()]
    target.write_text(json.dumps(entries), encoding='utf-8')
    return entries


def download_member(entry, target):
    if target.exists() and target.stat().st_size == entry['size']:
        if zlib.crc32(target.read_bytes()) == entry['crc']:
            return
    start = entry['offset']
    blob = get_range(start, min(SIZE-1, start+entry['compressed']+4095))
    if blob[:4] != b'PK\x03\x04':
        raise IOError('Invalid local ZIP header')
    filename_len, extra_len = struct.unpack_from('<HH', blob, 26)
    data_start = 30+filename_len+extra_len
    need = data_start+entry['compressed']
    if len(blob) < need:
        blob = get_range(start, start+need-1)
    raw = blob[data_start:need]
    content = zlib.decompress(raw, -15) if entry['method'] == 8 else raw
    if len(content) != entry['size'] or zlib.crc32(content) != entry['crc']:
        raise IOError('ZIP integrity validation failed')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)


def main():
    existing=ROOT/'data/grainset/manifest.json'
    if existing.exists():
        saved=json.loads(existing.read_text())
        valid=len(saved)==260
        for record in saved:
            for kind in ('image','mask'):
                path=existing.parent/record[kind]
                valid=valid and path.exists() and record.get(kind+'_sha256')==hashlib.sha256(path.read_bytes()).hexdigest()
        if valid:
            print('Existing subset verified: 260 source image/mask pairs; no network download needed.',flush=True)
            return
    entries = inventory()
    xml_path = SOURCE/'rice.xml'
    if not xml_path.exists():
        with urllib.request.urlopen('https://ndownloader.figshare.com/files/40761461', timeout=90) as response:
            xml_path.write_bytes(response.read())
    annotations = {o.findtext('ID'):o.findtext('DU_grain') for o in ET.parse(xml_path).getroot()}
    by_name = {e['name']:e for e in entries}
    root = ROOT/'data/grainset'
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root/'manifest.json'
    if manifest_path.exists():
        records = json.loads(manifest_path.read_text())
    else:
        rng = random.Random(20261207)
        records, used_groups = [], set()
        # Preserve the official test pool; hold out validation from official training.
        for split, pool, number in [('test','test',30), ('validation','train',20), ('train','train',80)]:
            for class_name, folder in [('NOR','0_NOR'), ('IM','7_IM')]:
                candidates = sorted(e['name'] for e in entries if f'rice/{pool}/{folder}/' in e['name'] and e['name'].endswith('.png'))
                rng.shuffle(candidates)
                count = 0
                for name in candidates:
                    stem = Path(name).stem
                    group = stem.rsplit('_',2)[0]
                    if group in used_groups:
                        continue
                    assert annotations[stem] == class_name
                    mask = f'rice/mask/{stem}.png'
                    if mask not in by_name:
                        continue
                    records.append(dict(id=stem, group=group, split=split, label=class_name,
                                        archive_image=name, archive_mask=mask,
                                        image=f'{split}/images/{stem}.png', mask=f'{split}/masks/{stem}.png'))
                    used_groups.add(group)
                    count += 1
                    if count == number:
                        break
                if count != number:
                    raise ValueError('Insufficient independent source groups')
        manifest_path.write_text(json.dumps(records,indent=2),encoding='utf-8')
    jobs = []
    for record in records:
        for kind in ('image','mask'):
            jobs.append((by_name[record['archive_'+kind]], root/record[kind]))
    def download(job):
        entry, target = job
        download_member(entry, target)
        return str(target)
    with ThreadPoolExecutor(max_workers=12) as executor:
        for i, _ in enumerate(executor.map(download, jobs), 1):
            if i % 40 == 0 or i == len(jobs):
                print(f'Downloaded and CRC-verified {i}/{len(jobs)} files',flush=True)
    for record in records:
        record['image_sha256'] = hashlib.sha256((root/record['image']).read_bytes()).hexdigest()
        record['mask_sha256'] = hashlib.sha256((root/record['mask']).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Source samples:',Counter((r['split'],r['label']) for r in records),flush=True)


if __name__ == '__main__':
    main()
