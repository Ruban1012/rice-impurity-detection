"""Materialize deterministic corruptions of the real source images, with provenance."""
import json
from pathlib import Path
import benchmark as b
import project


def main():
    records=json.loads((b.DATA/'manifest.json').read_text())
    root=b.ROOT/'data/noisy_grainset'
    metadata=[]
    for i,record in enumerate(records,1):
        image,foreground=b.load_record(record)
        impurity=foreground if record['label']=='IM' else foreground & False
        for condition in b.CONDITIONS:
            directory=root/record['split']/condition
            name=record['id']+'.png'
            project.save_rgb(directory/'images'/name,b.corrupt(image,condition,record['id']))
            project.save_mask(directory/'masks'/name,impurity)
            metadata.append(dict(source_id=record['id'],group=record['group'],split=record['split'],label=record['label'],
                                 condition=condition,image=str((directory/'images'/name).relative_to(root)).replace('\\','/'),
                                 mask=str((directory/'masks'/name).relative_to(root)).replace('\\','/')))
        if i%40==0: print(f'Prepared noisy dataset: {i}/{len(records)} sources',flush=True)
    (root/'manifest.json').write_text(json.dumps(dict(config=b.CONFIG,samples=metadata),indent=2),encoding='utf-8')
    print(f'Saved {len(metadata)} image/mask pairs in {root}',flush=True)


if __name__=='__main__':
    main()
