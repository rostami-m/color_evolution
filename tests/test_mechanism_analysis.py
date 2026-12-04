"""Prospective analysis tests; all numerical fixtures are explicitly synthetic."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('mechanism_analysis',ROOT/'scripts/scale_mechanism/analyze.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
DESIGN=json.loads((ROOT/'reproducibility/scale_mechanism/design.json').read_text())


def measurements_fixture():
    """Known linear factorial effects plus nonmonotonic heavy regression tails."""
    result={}
    for arm in DESIGN['conditions']:
        c=arm['condition'];p=arm['patch_size'];support=int(arm['dilation']>1)
        padding=int(arm['padding_mode']=='replicate');noise=int(arm['noise']=='coarse')
        neutral=int(arm['surround_mode']=='neutral');extended=int(arm['epochs']==320)
        readout=int(arm['readout']!='base')
        for mode in arm['models']:
            modefactor={'untrained':0,'classify':1,'regress':.2,'shuffled':.1}[mode]
            metrics={key:{} for key in a.BOOTSTRAP_METRICS}
            for s in arm['seeds']:
                values=dict(common9_local_BY=modefactor*(p/1000-support*.02),
                    common9_global_BY=modefactor*(p/1000-support*.02)+.3*readout,
                    amplitude_opponent_count=4-p/20+support+3*support*padding+5*support*noise+7*support*padding*noise,
                    normalized_threshold_fraction=modefactor*p/1000,
                    r2=(-1000 if s==60 else .2)+neutral*.5+extended*.1,
                    accuracy=.7,performance_test_rmse_kelvin=5000-neutral*1000-extended*200,
                    chromatic_amplitude=.1,continuous_D=.02,normalized_chromatic_energy=.3,
                    reference_gray_native_local_BY=.05,learned_b=.4 if readout else None)
                if c=='S1_p9_d1' and mode=='classify':values['common9_local_BY']=None
                for key in metrics:metrics[key][s]=values[key]
            result[f'{c}/{mode}']=dict(**arm,mode=mode,metrics={k:a.descriptive_summary(v,arm['seeds']) for k,v in metrics.items()})
    return result


def test_declared_families_coefficients_ties_missing_and_tails():
    plan=a.make_analysis_plan(DESIGN)
    assert plan==json.loads((ROOT/'reproducibility/scale_mechanism/analysis_plan.json').read_text())
    assert {f['id']:f['family_size'] for f in plan['families']}==dict(primary=16,support27=8,controls=12,normalized=4,
        factorial_two_way=16,factorial_three_way=8,readout=20,reference_cue=12,convergence=24)
    assert sum(len(arm['seeds']) for arm in DESIGN['conditions'])==1180
    assert sum(len(arm['seeds'])*len(arm['models']) for arm in DESIGN['conditions'])==4480
    measurements=measurements_fixture();results=a.infer(measurements,plan)
    by_id={r['id']:r for family in results.values() for r in family['contrasts']}
    assert by_id['S0/P1']['summary']['mean']==pytest.approx(.036)
    assert by_id['S0/P2']['summary']['mean']==pytest.approx(-1.8)
    assert by_id['S0/P3']['summary']['mean']==pytest.approx(-.02)
    assert by_id['S0/P4']['summary']['mean']==pytest.approx(1)
    assert by_id['S0/classify_minus_regress']['summary']['mean']==pytest.approx(.036*.8)
    assert by_id['S0/normalized_objective_interaction']['summary']['mean']==pytest.approx(.036*.8)
    assert by_id['S0/p27/support_x_padding/amplitude_opponent_count']['summary']['mean']==pytest.approx(6.5)
    assert by_id['S0/p27/support_x_noise/amplitude_opponent_count']['summary']['mean']==pytest.approx(8.5)
    assert by_id['S0/p27/support_x_padding_noise/amplitude_opponent_count']['summary']['mean']==pytest.approx(7)
    assert by_id['S0/p9/center_only_readout']['summary']['mean']==pytest.approx(.3)
    assert by_id['S0/p9/neutral/r2']['summary']['mean']==pytest.approx(.5)
    assert by_id['S0/p9/epochs320/r2']['summary']['mean']==pytest.approx(.1)
    missing=by_id['S1/P1']
    assert missing['summary']['n']==0 and missing['summary']['mean'] is None
    assert missing['summary']['ci95'] is None and missing['sign_test']['holm_p'] is None
    assert missing['sign_test']['holm_family_size']==16
    assert measurements['S0_p9_d1/regress']['metrics']['r2']['minimum']==-1000
    tie=a.exact_sign_test([0,0,None]);assert tie['two_sided_p']==1 and tie['n_ties']==2
    test=a.paired_linear_contrast('x','x',[(1,{60:1,61:None,62:3}),(-1,{60:0,61:1,62:None})],[60,61,62],10000,20261205,'positive')
    assert test['summary']['n']==1 and test['summary']['values_by_seed']=={'60':1.,'61':None,'62':None}
    # Undefined family slots still multiply a small observed p by the full family size.
    family=[dict(sign_test=dict(two_sided_p=.001)),dict(sign_test=dict(two_sided_p=None)),dict(sign_test=dict(two_sided_p=.02))]
    a.holm_family(family);assert family[0]['sign_test']['holm_p']==.003


def full_native_probe_fixture():
    native={};probes={}
    for arm in DESIGN['conditions']:
        c=arm['condition']
        for s in arm['seeds']:
            for mode in arm['models']:
                scalar=(s-60)/10000 if mode=='untrained' else arm['patch_size']/1000
                metrics=dict(legacy=dict(chromatic_power=[.2]*8,double_opponent_fraction=.25),
                    normalized_chromatic_power=.3,double_opponent_fraction=.125,double_opponency_score=.05,n_filters=8)
                perf={'r2':-1000. if s==60 else .2,'rmse_kelvin':6000.} if mode=='regress' else {'accuracy':.7}
                axes={axis:dict(simultaneous=[dict(surround_contrast=sign*.15,local_target_shift=sign*.01,readout_shift=sign*.02) for sign in (-1,1)]) for axis in ('BY','RG')}
                row=dict(mode=mode,seed=s,metrics=metrics,performance={part:dict(perf) for part in ('train','validation','test','illuminant_extrapolation')},
                         illusions=dict(axes=axes),cardinal_axes_reference_lms=[.1,.1,.1],learning_curve=[] if mode=='untrained' else [dict(epoch=1,loss=2.),dict(epoch=2,loss=1.)],
                         learned_or_fixed_b=.4 if arm['readout']=='learned_b' else None)
                native[(c,s,mode)]=row
                # Real full geometry coverage, including all 120 selected diagnostic models.
                for family,p,t,d in a.planned_geometries(arm,a.diagnostic_selected(c,mode,s,{r['condition']:r for r in DESIGN['conditions']})):
                    for axis in ('BY','RG'):
                        null=(c=='S1_p9_d1' and mode=='classify')
                        block=dict(normalized_shift=None if null else scalar,raw_signed_projection=0. if null else scalar,
                                   calibration_squared_norm=0. if null else 1.,raw_delta=[scalar,0.],calibration_slope=[0.,0.] if null else [1.,0.],raw_shift_l2=scalar)
                        probe=dict(source_condition=c,seed=s,mode=mode,family=family,patch_size=p,target_size=t,dilation=d,padding_mode=arm['padding_mode'],axis=axis,
                                   metrics={scope:(None if scope=='output_logits' and mode=='regress' else dict(block)) for scope in ('local_target','global_representation','local_boundary','local_interior','output_logits')})
                        probes[a.probe_key(probe)]=probe
    return native,probes


def test_full_4480_record_extraction_all_null_render_and_retention(tmp_path):
    native,probes=full_native_probe_fixture()
    assert len(native)==4480 and len(probes)==63360
    measurements,networks,curves=a.extract_measurements(native,probes,DESIGN)
    null=measurements['S1_p9_d1/classify']['metrics']['common9_local_BY']
    assert null['n']==0 and null['mean'] is None and null['ci95'] is None
    assert curves['S1/classify/common9_local_BY']['n_common']==0
    assert all(x['mean'] is None for x in curves['S1/classify/common9_local_BY']['per_size'].values())
    assert measurements['S0_p9_d1/regress']['metrics']['r2']['n']==20
    assert measurements['S0_p9_d1/regress']['metrics']['r2']['minimum']==-1000
    assert measurements['S0_p9_d1_readout_learned_b/classify']['metrics']['learned_b']['mean']==pytest.approx(.4)
    arms={r['condition']:r for r in DESIGN['conditions']}
    assert a.initialization_invariance(probes,arms)['max_absolute_difference']==0
    grid=a.summarize_probe_groups(probes,arms)
    prediction={c:dict(n_models_with_negative_r2=1,n_models_with_negative_predictions=1,
        predictions_below_zero_fraction=a.descriptive_summary({s:.01 for s in arm['seeds']},arm['seeds'])) for c,arm in arms.items()}
    artifact=dict(status='synthetic_test_fixture',counts=DESIGN['counts'],inference=a.infer(measurements,a.make_analysis_plan(DESIGN)),
        measurements=measurements,per_network=networks,size_curves=curves,probe_summaries=grid,
        prediction_diagnostics=dict(per_condition=prediction))
    a.write_outputs(artifact,tmp_path)
    assert (tmp_path/'summary.json').is_file() and len(list(tmp_path.glob('*.pdf')))==7
    assert 'undefined; n=0/20' in (tmp_path/'FINDINGS.md').read_text()
    assert sum(1 for _ in (tmp_path/'planned_contrasts.csv').open())==121
    assert len(json.loads((tmp_path/'summary.json').read_text())['per_network'])==4480
    # Raw and calibration quantities remain recorded when the normalized metric is undefined.
    assert measurements['S1_p9_d1/classify']['metrics']['common9_local_BY_calibration_squared_norm']['mean']==0
    print(f'SYNTHETIC_RENDER_PATH={tmp_path}')


def test_probe_geometry_and_functional_schema_match_frozen_evaluator():
    sys.path.insert(0,str(ROOT))
    spec=importlib.util.spec_from_file_location('mechanism_probes',ROOT/'scripts/scale_mechanism/probes.py')
    p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
    arms={r['condition']:r for r in DESIGN['conditions']}
    counts=0
    for c,arm in arms.items():
        for s in arm['seeds']:
            for mode in arm['models']:
                desc=dict(condition_family=arm['family'],partition=arm['partition'],training_patch_size=arm['patch_size'],training_dilation=arm['dilation'],seed=s,mode=mode)
                assert set(a.planned_geometries(arm,a.diagnostic_selected(c,mode,s,arms)))==set(p.induction_geometries(desc))
                counts+=2*len(a.planned_geometries(arm,a.diagnostic_selected(c,mode,s,arms)))
    assert counts==63360
    # A real initialized network establishes the true functional response schema.
    from revision.models import make_model
    net=make_model(dict(patch_size=9,dilation=1),60)
    rows=list(p.functional_probe(net,np.array([.10708526937035828,.10174678019485514,.08126598591845993])))
    assert len(rows)==114
    expanded=[]
    for s in a.DIAGNOSTIC_SEEDS:
        for r in rows: expanded.append(dict(r,source_condition='S0_p9_d1',seed=s,mode='untrained'))
    result=a.functional_diagnostics(expanded,arms)
    assert result['n_rows']==1140 and len(result['per_network_cone_sign_counts'])==30
    assert all(r['summary']['n']==10 for r in result['response_summaries'])
