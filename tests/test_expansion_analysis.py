"""Expansion inference, gray identity, complete cohort rendering, and provenance."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE=Path(__file__).resolve().parents[1]/'scripts/scale_expansion/analyze.py'
SPEC=importlib.util.spec_from_file_location('expansion_analysis',MODULE)
a=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(a)
GRAY=[.107,.102,.081]

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))

def protocol():
    partitions={
        'S0':dict(train=[1,2,4,5],validation=[3,6],test=[7,8]),
        'S1':dict(train=[1,2,7,8],validation=[4,5],test=[3,6]),
        'S2':dict(train=[3,6,7,8],validation=[1,2],test=[4,5]),
        'S3':dict(train=[3,4,5,6],validation=[7,8],test=[1,2])}
    return dict(study='SYNTHETIC_TEST_ONLY',status='Synthetic test fixture; not an experiment',
                conditions=[dict(condition=c,**d) for c,d in a.expected_conditions().items()],partitions=partitions,
                training=dict(seeds=a.SEEDS,models=list(a.MODES)),
                analysis=dict(bootstrap_draws=10000,bootstrap_seed=20261204,confirmation_family_size=16,control_family_size=12,support_family_size=4),
                frozen_sweep=dict(probe_geometries=a.GEOMETRIES,axes=['BY','RG'],reference_gray_lms=GRAY),
                scientific_source_sha256={},inputs=dict(historical_summary_paths=[]))


def fake_block(value):
    return dict(normalized_shift=value,raw_signed_projection=.01,calibration_squared_norm=.5,
                raw_delta=[.1,.2],calibration_slope=[.2,.3])


class ExpansionAnalysisTests(unittest.TestCase):
    def test_plan_requires_fresh_seeds_balanced_scenes_all_conditions_and_families(self):
        p=protocol();self.assertEqual(len(a.plan_from_protocol(p)['conditions']),15)
        p['training']['seeds']=list(range(40,50))
        with self.assertRaisesRegex(ValueError,'fresh seeds'):a.plan_from_protocol(p)
        p=protocol();p['partitions']['S1']['test']=[1,2]
        with self.assertRaisesRegex(ValueError,'overlap'):a.plan_from_protocol(p)
        p=protocol();p['analysis']['confirmation_family_size']=4
        with self.assertRaisesRegex(ValueError,'Multiplicity'):a.plan_from_protocol(p)

    def test_exact_contrast_coefficients_common_gray_h2_and_fixed_families(self):
        plan=a.plan_from_protocol(protocol());native={};sweep={}
        for c,d in plan['conditions'].items():
            for seed in a.SEEDS:
                for mode in a.MODES:
                    native[c,seed,mode]=dict(amplitude_opponent_count=100-d['patch_size'],local_BY=999.)
                    for probe,dilation in a.GEOMETRIES:
                        for axis in ['BY','RG']:
                            value=d['patch_size']/100+probe/1000 if mode=='classify' else probe/1000
                            # Native JSON sentinel999 must never enter H2.
                            if c=='S1_p45_d1' and seed==50 and mode=='classify': value=None
                            sweep[c,seed,mode,probe,dilation,axis]=dict(metrics=dict(local_target=fake_block(value)))
        result=a.infer(native,sweep,plan)
        self.assertEqual([len(result[k]) for k in ['primary_family','control_family','support_family']],[16,12,4])
        h1,h2,h3,h4=result['primary_family'][:4]
        self.assertAlmostEqual(h1['summary']['mean'],.06)
        self.assertAlmostEqual(h2['summary']['mean'],.396)
        self.assertAlmostEqual(h3['summary']['mean'],-6)
        self.assertAlmostEqual(h4['summary']['mean'],-.24)
        self.assertEqual(result['primary_family'][5]['summary']['n'],9)
        self.assertTrue(all(r['sign_test']['holm_family_size']==16 for r in result['primary_family']))
        self.assertTrue(all(r['sign_test']['holm_family_size']==12 for r in result['control_family']))
        self.assertTrue(all(r['sign_test']['holm_family_size']==4 for r in result['support_family']))
        ties=a.exact_sign_test([0.,0.,None]);self.assertEqual(ties['two_sided_p'],1);self.assertEqual(ties['n_ties'],2)
        rows=[dict(sign_test=a.exact_sign_test([1.]*5)),dict(sign_test=a.exact_sign_test([None]))]
        a.holm_family(rows);self.assertEqual(rows[0]['sign_test']['holm_p'],.125);self.assertIsNone(rows[1]['sign_test']['holm_p'])

    def test_complete_600_network_13200_probe_render_and_tampering(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_expansion_') as directory:
            root=Path(directory).resolve();run=root/'run';run.mkdir()
            protocol_path=run/'protocol.json';dump(protocol_path,protocol());plan=a.plan_from_protocol(protocol())
            source_hashes={};config_hashes={};sweep_rows=[];prediction_rows=[]
            for c,d in plan['conditions'].items():
                for seed in a.SEEDS:
                    ident=f'E1_{c}_s{seed:02d}'
                    cfg=dict(id=ident,stage='E1',seed=seed,condition=c,patch_size=d['patch_size'],dilation=d['dilation'],noise='iid',
                             n_train=4000,n_validation=800,n_test=1000,epochs=80,batch_size=128,models=list(a.MODES),probes=True,decode=True,training_device='mps')
                    config_path=run/'configs'/f'{ident}.json';dump(config_path,cfg);config_hashes[str(config_path)]=a.sha256(config_path)
                    job=run/'jobs'/ident
                    dump(job/'done.json',dict(status='complete',models=list(a.MODES),config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()))
                    for mode in a.MODES:
                        null=mode=='classify' and (seed==50 or c=='S2_p15_d1')
                        native_gray=[v+.01*int(d['partition'][1:]) for v in GRAY]
                        native=dict(mode=mode,seed=seed,config=cfg,precision='float32',analysis_device='cpu',
                                    training_device='cpu_initialization' if mode=='untrained' else 'mps',
                                    learning_curve=[] if mode=='untrained' else [dict(epoch=i) for i in range(1,81)],
                                    cardinal_axes_reference_lms=native_gray,
                                    metrics=dict(legacy=dict(chromatic_power=[.5]*8,double_opponent_fraction=.25),n_filters=8,
                                                 normalized_chromatic_power=.5,double_opponent_fraction=.125,double_opponency_score=.1),
                                    performance={p:dict(r2=-.2,rmse_kelvin=1200.) if mode=='regress' else dict(accuracy=.7)
                                                 for p in ['train','validation','test','illuminant_extrapolation']},
                                    illusions=dict(contrast_amplitude=.15,receptive_field_radius=d['dilation'],
                                                   geometry=dict(patch_size=d['patch_size'],target_size=d['patch_size']//3),
                                                   axes={axis:dict(simultaneous=[dict(surround_contrast=sign*.15,local_target_shift=None if null else sign*.999,readout_shift=sign*.1)
                                                                                for sign in [-1,1]]) for axis in ['BY','RG']}))
                        rp=job/f'{mode}.json';dump(rp,native);source_hashes[str(rp)]=a.sha256(rp)
                        cp=job/f'{mode}.pt';cp.write_bytes(b'SYNTHETIC_NOT_TORCH');source_hashes[str(cp)]=a.sha256(cp)
                        for probe,dilation in a.GEOMETRIES:
                            for axis in ['BY','RG']:
                                value=None if null else (1./probe + (0. if mode=='untrained' else d['patch_size']/1000))
                                sweep_rows.append(dict(source_condition=c,split=d['partition'],training_patch_size=d['patch_size'],training_dilation=d['dilation'],
                                                       seed=seed,mode=mode,patch_size=probe,target_size=probe//3,dilation=dilation,axis=axis,
                                                       probe_gray_kind='common_original_training_gray',probe_gray_lms=GRAY,native_gray_lms=native_gray,
                                                       source_checkpoint=str(cp),source_checkpoint_sha256=source_hashes[str(cp)],source_config=cfg,
                                                       metrics={scope:fake_block(value) for scope in ['local_target','global_representation','local_interior']}))
                    prediction_rows.append(dict(job=ident,condition=c,partition=d['partition'],seed=seed,patch_size=d['patch_size'],dilation=d['dilation'],
                                                n_test=1000,recorded_metrics=dict(r2=-.2,rmse_kelvin=1200.),independent_metrics=dict(r2=-.2,rmse_kelvin=1200.),
                                                absolute_metric_differences=dict(r2=0.,rmse_kelvin=0.),predictions_below_zero=2,predictions_below_3000=5,predictions_above_25000=0,
                                                all_finite=True))
            dump(run/'freeze.json',dict(files={str(protocol_path):a.sha256(protocol_path),**config_hashes}))
            dump(run/'completion_audit.json',dict(status='passed',protocol_sha256=a.sha256(protocol_path),completed_jobs=150,model_json_records=600,
                                                  model_checkpoints=600,source_files_sha256=source_hashes))
            rows_path=root/'sweep/frozen_sweep_per_seed.json';dump(rows_path,sweep_rows)
            native_path=root/'sweep/native_gray_probe_per_seed.json';dump(native_path,[dict(synthetic=True)]*1200)
            sw=dict(status='complete',source_run=str(run),protocol_sha256=a.sha256(protocol_path),n_source_networks=600,n_sweep_rows=13200,n_native_gray_rows=1200,
                    frozen_sweep_rows_sha256=a.sha256(rows_path),native_gray_probe_rows_sha256=a.sha256(native_path),reference_gray_lms=GRAY,
                    native_compatibility=dict(passed=True,checks=6000,native_axis_rows=1200),source_hashes=source_hashes)
            sweep_path=root/'sweep/summary.json';dump(sweep_path,sw)
            predictions=run/'regression_test_predictions.json';dump(predictions,dict(synthetic=True))
            prediction_audit=dict(status='passed',model_count=150,protocol_sha256=a.sha256(protocol_path),rows=prediction_rows,
                                  source_files_sha256={k:v for k,v in source_hashes.items() if Path(k).stem=='regress'},
                                  per_trial_predictions=str(predictions),per_trial_predictions_sha256=a.sha256(predictions))
            dump(run/'regression_prediction_audit.json',prediction_audit)
            output=root/'analysis'
            result=a.analyze(run,protocol_path,rows_path,sweep_path,output)
            self.assertEqual(result['records'],600);self.assertEqual(result['configurations'],150)
            self.assertEqual(result['inference']['primary_family'][1]['summary']['n'],9)
            self.assertLess(result['inference']['primary_family'][1]['summary']['mean'],0)
            self.assertEqual(result['initialization_invariance']['max_absolute_difference'],0)
            # A complete condition can have undefined calibration at every
            # seed. Preserve its n=0 summaries, paired curves and untestable
            # hypotheses, and still render every planned table/figure.
            null_summary=result['measurements']['S2_p15_d1/classify']['metrics']['common9_local_BY']
            self.assertEqual(null_summary['n'],0)
            self.assertEqual(null_summary['n_total'],10)
            self.assertIsNone(null_summary['mean'])
            self.assertIsNone(null_summary['ci95'])
            self.assertTrue(all(v is None for v in null_summary['values_by_seed'].values()))
            null_curve=result['curves']['S2/classify/common9_local_BY']
            self.assertEqual(null_curve['n_common'],0)
            self.assertTrue(all(r['mean'] is None and r['n']==0 for r in null_curve['per_size'].values()))
            null_test=next(r for r in result['inference']['primary_family'] if r['id']=='S2/H1')
            self.assertEqual(null_test['summary']['n'],0)
            self.assertIsNone(null_test['sign_test']['two_sided_p'])
            self.assertIsNone(null_test['sign_test']['holm_p'])
            self.assertEqual(null_test['sign_test']['holm_family_size'],16)
            self.assertIn('undefined; n=0/10',(output/'FINDINGS.md').read_text())
            self.assertEqual(result['prediction_diagnostics']['per_condition']['S0_p9_d1']['negative_predictions_total'],20)
            self.assertAlmostEqual(result['measurements']['S1_p9_d1/classify']['metrics']['production_native_gray_local_BY']['mean'],.999)
            self.assertNotAlmostEqual(result['measurements']['S1_p9_d1/classify']['metrics']['reference_gray_native_local_BY']['mean'],.999)
            for name in ['summary.json','FINDINGS.md','network_measurements.csv','planned_contrasts.csv','manifest.json',
                         'partition_size_curves.png','representation_performance_diagnostics.png','support_training_controls.png','prespecified_contrasts.png']:
                self.assertGreater((output/name).stat().st_size,100)
            with self.assertRaises(FileExistsError):a.analyze(run,protocol_path,rows_path,sweep_path,output)
            # A changed common gray must be rejected even if rows are rehashed.
            sweep_rows[0]['probe_gray_lms']=[0.,0.,0.];dump(rows_path,sweep_rows);sw['frozen_sweep_rows_sha256']=a.sha256(rows_path);dump(sweep_path,sw)
            with self.assertRaisesRegex(ValueError,'identical common reference gray'):
                a.analyze(run,protocol_path,rows_path,sweep_path,root/'bad_gray')
            self.assertFalse((root/'bad_gray').exists())
            sweep_rows[0]['probe_gray_lms']=GRAY;dump(rows_path,sweep_rows);sw['frozen_sweep_rows_sha256']=a.sha256(rows_path);dump(sweep_path,sw)
            rp=run/'jobs/E1_S0_p15_d1_s50/classify.json';row=json.loads(rp.read_text());row['metrics']['legacy']['double_opponent_fraction']=.75;dump(rp,row)
            with self.assertRaisesRegex(ValueError,'changed after the completion audit'):
                a.analyze(run,protocol_path,rows_path,sweep_path,root/'bad_native')
            self.assertFalse((root/'bad_native').exists())


if __name__=='__main__':unittest.main()
