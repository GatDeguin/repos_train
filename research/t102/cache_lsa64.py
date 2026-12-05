"""Verify the complete archived extraction without loading any pose matrix or test labels for inference."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

def verify(path):
    pin='27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2'
    with path.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert sha==pin
    with zipfile.ZipFile(path) as archive:
        receipts=json.loads(archive.read('SHA256SUMS.json'))
        inventory=json.loads(archive.read('inventory.json'))
        assert len(archive.namelist())==len(set(archive.namelist()))
        assert set(receipts)==set(archive.namelist())-{'SHA256SUMS.json'}
        for name,digest in receipts.items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==digest
        members={x for x in receipts if x.startswith('poses/')}
        expected={f'poses/{c:03d}_{s:03d}_{r:03d}.npz' for c in range(1,65) for s in range(1,11) for r in range(1,6)}
        assert members==expected
        return {'archive_sha256':sha,'payload_hashes_verified':len(receipts),'unique_pose_files':len(members),
                'complete_grid':{'classes':64,'recorded_signers':10,'repetitions':5},
                'extractor_sha256_from_inventory':inventory['extractor_sha256'],
                'method':'Verified all compressed-member CRC via ZipFile.read and all SHA-256 receipts. Complete expected path grid. No NPZ arrays parsed, model run or camera.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path)
    print(json.dumps(verify(p.parse_args().archive),indent=2))
