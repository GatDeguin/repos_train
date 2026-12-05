import sys,json
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
src,models,out,native,manifest=map(Path,sys.argv[1:])
spec=spec_from_file_location('native_signal',native);module=module_from_spec(spec);spec.loader.exec_module(module)
out.mkdir(parents=True,exist_ok=True)
eligible=[r for r in json.loads(manifest.read_text()) if r['split']=='development' and r['id'] not in {'sign_166','sign_464'}]
assert len(eligible)==14 and len(set(r['id'] for r in eligible))==14
for r in sorted(eligible,key=lambda v:v['id']):
    file=src/'development'/'B'/(r['id']+'.mp4')
    module.extract(file,out/(r['id']+'.json'),models)
