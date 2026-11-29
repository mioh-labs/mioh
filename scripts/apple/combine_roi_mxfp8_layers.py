"""Combine experimental layer catalogs; share one native scratch-buffer pool.

Payloads stay in the original experiment directories. This does not produce
an application pack and never changes production metadata.
"""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layers',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    catalog={'layers':[],'linears':[],'remaining_bytes':0,'provenance':[]}
    source=None
    for index,layer in enumerate(a.layers):
        layer=layer.resolve();data=json.loads((layer/'catalog.json').read_text())
        shader=(layer/'kernels.metal').read_bytes()
        if source is not None and source!=shader:raise ValueError('Incompatible kernel sources')
        source=shader
        prefix=f'layer{index}.';relative=os.path.relpath(layer,a.output.resolve())
        catalog['layers'].append({'prefix':prefix,'path':relative})
        catalog['remaining_bytes']+=data['remaining_bytes']
        catalog['provenance'].append(data.get('provenance',{}))
        for entry in data['linears']:
            catalog['linears'].append({**entry,'name':prefix+entry['name'],
                                      'path':str(Path(relative)/entry['path'])})
    (a.output/'catalog.json').write_text(json.dumps(catalog,indent=2))
    (a.output/'kernels.metal').write_bytes(source)
    print('combined layers:',len(a.layers),flush=True)


if __name__=='__main__':main()
