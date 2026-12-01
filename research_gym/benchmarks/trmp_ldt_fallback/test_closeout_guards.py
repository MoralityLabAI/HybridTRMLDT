import json
import tempfile
import unittest
from pathlib import Path
from closeout_guards import (
    DATASETS, MANIFEST_NAME, assert_confirmation_seed, generation_scope,
    seal_registration, sha256, validate_export_manifest,
)


class Guards(unittest.TestCase):
    def test_confirmation_custody(self):
        for seed in (8_000_100, 9_000_100, 9_010_100):
            with self.assertRaises(ValueError):
                assert_confirmation_seed(seed)
        with self.assertRaises(ValueError):
            with generation_scope('confirm_v2', [0]):
                self.fail('retired root permitted')
        with self.assertRaises(ValueError):
            with generation_scope('confirm_v2', [1]):
                self.fail('unregistered root permitted')
        with self.assertRaises(ValueError):
            with generation_scope('dev', [100]):
                self.fail('namespace overflow permitted')
        with generation_scope('exposed_gym01_diagnostic', [0]):
            assert_confirmation_seed(8_000_100)
        with self.assertRaises(ValueError):
            assert_confirmation_seed(8_000_100)

    def test_registration_scope_without_generating_formulas(self):
        r = seal_registration(dict(confirm_seed_base=9_000_000, confirm_split='confirm_v2',
            confirm_root_indices=[1], frozen_controller_manifest_sha256='a'*64,
            evalmath_preflight_summary={'decision':'READY_FOR_CONFIRMATION'}))
        with generation_scope('confirm_v2', [1], r):
            assert_confirmation_seed(9_010_100)
            with self.assertRaises(ValueError):
                assert_confirmation_seed(9_020_100)
        with self.assertRaises(ValueError):
            assert_confirmation_seed(9_010_100)
        r['confirm_seed_base'] += 1
        with self.assertRaises(ValueError):
            with generation_scope('confirm_v2', [1], r):
                self.fail('altered registration accepted')

    def fixture(self, root):
        rows = []
        for i, split in enumerate(('train', 'calibration_routing')):
            fhash = sha256(str(i).encode()); cdata = b'cnf'+bytes([i]); pdata = b'sat'+bytes([i]); ahash = sha256(pdata)
            cp = f'cas/cnf/{fhash}.cnf.gz'; pp = f'cas/sat/{ahash}.sat.json'
            for p, data in ((cp,cdata),(pp,pdata)):
                (root/p).parent.mkdir(parents=True, exist_ok=True); (root/p).write_bytes(data)
            rows.append(dict(schema='datagoblin.trmp_ldt_fallback.trajectory.v2',split=split,
                root_id='dev_root_000' if i==0 else 'calibration_root_000',formula_sha256=fhash,family='random_3sat',
                outcome=dict(epistemic_label='independent_sat_certificate',status='SAT',eligible_for_proof_training=True),
                action_supervision={'is_optimal_action_label':False},cnf_artifact=dict(formula_sha256=fhash,relpath=cp,
                    compressed_sha256=sha256(cdata),compressed_bytes=len(cdata)),proof_artifact=dict(assignment_sha256=ahash,
                    relpath=pp,artifact_sha256=sha256(pdata),bytes=len(pdata))))
        manifest = dict(schema='TRMP-LDT-FALLBACK-GYM-02/verifier_backed_training_manifest/v2',
            deployment_reference_policy='tuned_static',files={},custody={'max_per_root':1},
            training_candidate_breakdown={'by_epistemic_label':{'independent_sat_certificate':1},'by_family':{'random_3sat':1}},
            routing_eval_breakdown={'by_epistemic_label':{'independent_sat_certificate':1}})
        for (key, fname), row in zip(DATASETS.items(), rows):
            data = (json.dumps(row)+'\n').encode(); (root/fname).write_bytes(data)
            manifest['files'][key] = dict(filename=fname,records=1,bytes=len(data),sha256=sha256(data))
        files = [p for p in (root/'cas').rglob('*') if p.is_file()]
        manifest['files']['content_addressed_store'] = dict(directory='cas/',file_count=len(files),total_bytes=sum(p.stat().st_size for p in files))
        (root/MANIFEST_NAME).write_text(json.dumps(manifest))
        return manifest, rows

    def test_envelope_and_pinned_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); manifest,_=self.fixture(root)
            train,routing,digest=validate_export_manifest(root)
            self.assertEqual((len(train),len(routing)),(1,1))
            validate_export_manifest(root,expected_manifest_sha256=digest)
            manifest['custody']['max_per_root']=2; (root/MANIFEST_NAME).write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                validate_export_manifest(root,expected_manifest_sha256=digest)

    def test_empty_or_missing_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); manifest,_=self.fixture(root); key=next(iter(DATASETS)); p=root/DATASETS[key]
            p.write_bytes(b''); manifest['files'][key].update(records=0,bytes=0,sha256=sha256(b'')); (root/MANIFEST_NAME).write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): validate_export_manifest(root)
            p.unlink()
            with self.assertRaises(FileNotFoundError): validate_export_manifest(root)

    def test_path_traversal_and_digest_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); manifest,rows=self.fixture(root); key=next(iter(DATASETS)); p=root/DATASETS[key]
            rows[0]['cnf_artifact']['relpath']='../escape.cnf.gz'
            raw=(json.dumps(rows[0])+'\n').encode(); p.write_bytes(raw); manifest['files'][key].update(bytes=len(raw),sha256=sha256(raw)); (root/MANIFEST_NAME).write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): validate_export_manifest(root)
            manifest,rows=self.fixture(root); (root/rows[0]['cnf_artifact']['relpath']).write_bytes(b'tamper')
            with self.assertRaises(ValueError): validate_export_manifest(root)

    def test_cross_split_hash_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); manifest,rows=self.fixture(root); key='routing_eval_records'; p=root/DATASETS[key]
            rows[1]['formula_sha256']=rows[0]['formula_sha256']; rows[1]['cnf_artifact']=rows[0]['cnf_artifact']
            raw=(json.dumps(rows[1])+'\n').encode(); p.write_bytes(raw); manifest['files'][key].update(bytes=len(raw),sha256=sha256(raw)); (root/MANIFEST_NAME).write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'cross-split'): validate_export_manifest(root)

if __name__=='__main__': unittest.main()
