"""Synthetic tests for block construction, leakage guards and freeze semantics."""
import json
import contextlib
import io
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools import diagnose_vnoip_blocks as blocks
from tools import extract_vnoip_probe_features as ext
from tools import fit_vnoip_feature_probes as fit


def arrays(n=15, offset=0):
    rng=np.random.default_rng(7+offset)
    out={k:rng.normal(size=(n,*shape)).astype(np.float32) for k,shape in ext.SHAPES.items()}
    out.update(raw_cascade_id=np.asarray([str(offset+i) for i in range(n)]),
        target=np.arange(n,dtype=np.int64)%8,observed_length=np.arange(n,dtype=np.int64))
    for p in ('p','q'):
        out[f'{p}_scale']=np.full((n,64),.5,dtype=np.float32)
        out[f'{p}_summary']=ext.latent_summary(out[f'{p}_mu'],out[f'{p}_scale'],out[f'{p}_h'])
    out['p_readout']=np.arange(n,dtype=np.float32);out['q_readout']=out['p_readout'].copy()
    return out


class BlockMatrixTests(unittest.TestCase):
    def test_all_block_dimensions_and_order(self):
        a=arrays(3)
        self.assertEqual(len(blocks.block_specs()),30)
        self.assertEqual(len(blocks.feature_names()),61)
        expected={'mu':64,'scale':64,'distribution':128,'h_all':512,'h_summary':264,
                  **{f'h_t{i}':64 for i in range(8)},'distribution_h_all':640,
                  'distribution_h_summary':392}
        for name,spec in blocks.block_specs().items():
            x=blocks.block_matrix(a,name)
            self.assertEqual(x.shape,(3,expected[spec['label']]))
        np.testing.assert_array_equal(blocks.block_matrix(a,'p_h_all')[:,3*64+17],a['p_h'][:,3,17])
        np.testing.assert_array_equal(blocks.block_matrix(a,'p_h_summary')[:,:64],a['p_summary'][:,128:192])
        np.testing.assert_array_equal(blocks.feature_matrix(a,'c_p_distribution_h_all')[:,:64],a['c'])

    def test_stability_selects_h_all_vs_summary_width(self):
        a=arrays(4);h=a['p_h'];summary=a['p_summary']
        full=blocks._stability_matrix(a,'p','h_all','c_distribution_block',h,summary,a['p_mu'],a['p_scale'])
        compact=blocks._stability_matrix(a,'p','h_summary','c_distribution_block',h,summary,a['p_mu'],a['p_scale'])
        self.assertEqual(full.shape,(4,64+128+512));self.assertEqual(compact.shape,(4,64+128+264))

    def test_paired_delta_direction_and_constant_trigger(self):
        y=np.array([0.,2.,4.,8.]); bad=np.full(4,20.); good=y.copy()
        ci=blocks.paired_delta(bad,good,y,np.tile(np.arange(4),(1000,1)))
        self.assertGreater(ci['delta_msle'],0);self.assertTrue(ci['positive_ci'])
        reverse=blocks.paired_delta(good,bad,y,np.tile(np.arange(4),(1000,1)))
        self.assertLess(reverse['delta_msle'],0)

    def test_state_trigger_is_train_oof_and_target_mode_separated(self):
        y=np.tile(np.array([0.,1.,4.,10.,2.]),4);assignment=np.arange(len(y))%5
        pred={}
        for mode in fit.TARGETS:
            for name in ('c_only',*[f'{p}_{b}_only' for p in ('p','q') for b in ('h_all','h_summary')],
                *[f'c_{p}_{b}' for p in ('p','q') for b in ('h_all','h_summary')],
                *[f'c_{p}_distribution' for p in ('p','q')],
                *[f'c_{p}_distribution_{b}' for p in ('p','q') for b in ('h_all','h_summary')]):
                pred[f'{mode}/{name}']=np.zeros(len(y))
        pred['raw/p_h_all_only']=y.copy()
        result=blocks.state_trigger(pred,y,assignment,blocks.bootstrap_indices(len(y)))
        self.assertTrue(result['triggered'])
        self.assertTrue(all(item['mode']=='raw' for item in result['items']))
        self.assertTrue(any(item['block']=='h_all' and item['path']=='p' for item in result['items']))
        pred['raw/p_h_all_only']=np.zeros(len(y));pred['log1p/p_h_all_only']=y.copy()
        reverse=blocks.state_trigger(pred,y,assignment,blocks.bootstrap_indices(len(y)))
        self.assertTrue(reverse['triggered'])
        self.assertTrue(all(item['mode']=='log1p' for item in reverse['items']))
        labels=[(i['mode'],i['path'],i['block'],i['variant'],i['comparison']) for i in reverse['items']]
        self.assertEqual(len(labels),len(set(labels)))

    def test_fold_scalers_and_svd_reused_across_alpha_and_target(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(25,4));y=np.arange(25,dtype=float)
        assignment=np.arange(25)%5
        calls=[];original=fit.ridge_svd
        def counted(value): calls.append(value.shape);return original(value)
        with patch.object(fit,'ridge_svd',side_effect=counted):
            cache=blocks.make_fold_cache(x,assignment)
            blocks.selected_ridge(x,y,assignment,'raw','toy',cache)
            blocks.selected_ridge(x,y,assignment,'log1p','toy',cache)
        self.assertEqual(len(calls),7)  # five shared fold SVDs plus one final refit SVD per target mode
        for fold,item in enumerate(cache):
            train_idx=item[0];self.assertTrue(np.all(assignment[train_idx]!=fold))


class SyntheticDriverTests(unittest.TestCase):
    def test_blocks_driver_locks_before_valid_and_rejects_model_tamper(self):
        train,valid=arrays(15),arrays(10,100)
        folds={'seed':7,'method':'StratifiedGroupKFold','raw_cascade_id':train['raw_cascade_id'].tolist(),
               'fold':(np.arange(15)%5).tolist()}
        manifest={'files':{'train':{},'valid':{}},'checkpoint':{'sha256':'frozen'}}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            root=Path(temp);out=root/'blocks';out.mkdir()
            opened=[]
            def load(_directory,_manifest,_folds,split,_count):
                opened.append(split)
                if split=='valid':
                    selection=json.loads((out/'cv_selection.json').read_text())
                    self.assertFalse(selection['valid_used_for_selection'])
                    model=out/'models'/'raw_c_only.npz'
                    data=model.read_bytes();model.write_bytes(data+b'changed')
                    return valid
                return train
            def lineage(_):return manifest,folds,{'sha256':'m','bytes':1},{'sha256':'f','bytes':1}
            def cheap(x,target,assignment,mode,name,fold_cache=None):
                mean,scale=fit.scaler_fit(x);model={'mean':mean,'scale':scale,'coef':np.zeros(x.shape[1]),'intercept':np.asarray(float(target.mean()))}
                oof=np.full(len(target),float(target.mean()))
                rec={'hyperparameters':{'alpha':1.},'mean_msle':1.,'std_msle':0.,
                    'folds':[{'held_metrics':{'msle':1.}} for _ in range(5)],'_oof':oof}
                return rec,model,[rec]
            with patch.object(blocks,'validate_feature_lineage',side_effect=lineage),\
                 patch.object(blocks,'load_split',side_effect=load),\
                 patch.object(blocks,'selected_ridge',side_effect=cheap):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError,'Locked Ridge hash mismatch'):
                        blocks.run_blocks(SimpleNamespace(features=root,output=out),{'status':'RUNNING'})
            self.assertEqual(opened,['train','valid'])
            selection=json.loads((out/'cv_selection.json').read_text())
            self.assertEqual(len(selection['models']),122)
            self.assertEqual(len(list((out/'models').glob('*.npz'))),122)

    def test_stability_success_path_state_hashes_lock_and_id_order(self):
        train,valid=arrays(15),arrays(10,100)
        folds={'seed':7,'method':'StratifiedGroupKFold','raw_cascade_id':train['raw_cascade_id'].tolist(),
               'fold':(np.arange(15)%5).tolist()}
        manifest={'files':{'train':{},'valid':{}},'checkpoint':{'sha256':'frozen'}}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            root=Path(temp); block_out=root/'blocks';block_out.mkdir()
            states_out=root/'states';states_out.mkdir();stability_out=root/'stability';stability_out.mkdir()
            def lineage(_):return manifest,folds,{'sha256':'m','bytes':1},{'sha256':'f','bytes':1}
            def load_stability(_directory,_manifest,_folds,split,_count):
                if split=='valid':
                    selection=json.loads((stability_out/'cv_selection.json').read_text())
                    self.assertFalse(selection['valid_used_for_selection'])
                    self.assertEqual(len(selection['selected']),120)
                    self.assertEqual(len(list((stability_out/'models').glob('*.npz'))),120)
                return train if split=='train' else valid
            def cheap(x,target,assignment,mode,name,fold_cache=None):
                mean,scale=fit.scaler_fit(x);transformed=fit.transformed_target(target,mode)
                model={'mean':mean,'scale':scale,'coef':np.zeros(x.shape[1]),'intercept':np.asarray(float(transformed.mean()))}
                oof=fit.inverse_target(np.full(len(target),transformed.mean()),mode)
                rec={'hyperparameters':{'alpha':1.},'mean_msle':1.,'std_msle':0.,
                    'folds':[{'fold':i,'held_metrics':{'msle':1.}} for i in range(5)],'_oof':oof}
                return rec,model,[rec]
            with patch.object(blocks,'validate_feature_lineage',side_effect=lineage),\
                 patch.object(blocks,'load_split',side_effect=lambda _d,_m,_f,s,_c:train if s=='train' else valid),\
                 patch.object(blocks,'selected_ridge',side_effect=cheap),\
                 contextlib.redirect_stdout(io.StringIO()):
                blocks.run_blocks(SimpleNamespace(features=root,output=block_out),{'status':'RUNNING'})
            br={'phase':'blocks','status':'COMPLETE','feature_manifest':{'sha256':'m','bytes':1},
                'folds':{'sha256':'f','bytes':1},'models':{},'states_trigger':{'triggered':True},
                'selection_sha':None}
            for mode in fit.TARGETS:
                for name in blocks.feature_names():
                    path=block_out/'models'/f'{mode}_{name}.npz'
                    br['models'][f'{mode}/{name}']={'alpha':1.,'model_file':{'name':str(path.relative_to(block_out)),**ext.fingerprint(path)}}
            br['selection_sha']=ext.fingerprint(block_out/'cv_selection.json')
            ext.write_json(block_out/'diagnostic_report.json',br)
            state_manifest={'phase':'states','status':'STATES_COMPLETE','feature_manifest':br['feature_manifest'],
                'folds':br['folds'],'state_files':{'train':{},'valid':{}},
                'checkpoint_sha_unchanged':True,'model_state_unchanged':True,'parameter_gradients_absent':True,
                'source_environment':{'checkpoint':{'sha256':ext.CHECKPOINT_SHA}},
                'baseline':{'valid_original_readout_msle':ext.EXPECTED_MSLE},
                'state_id_order':{'train':train['raw_cascade_id'].tolist(),'valid':valid['raw_cascade_id'].tolist()}}
            for split,a in (('train',train),('valid',valid)):
                for tag in ('det','1','2','3','4'):
                    state_manifest['state_files'][split][tag]={}
                    for p in ('p','q'):
                        h=a[f'{p}_h'].copy() if tag=='det' else a[f'{p}_h'].copy()+int(tag)*.01
                        path=states_out/f'{split}_{p}_state_{tag}.npz'
                        np.savez_compressed(path,h=h,log=a[f'{p}_log'],readout=a[f'{p}_readout'])
                        state_manifest['state_files'][split][tag][p]={'name':path.name,**ext.fingerprint(path)}
            ext.write_json(states_out/'diagnostic_report.json',state_manifest)
            with patch.object(blocks,'validate_feature_lineage',side_effect=lineage),\
                 patch.object(blocks,'load_split',side_effect=load_stability),\
                 patch.object(blocks,'selected_ridge',side_effect=cheap),contextlib.redirect_stdout(io.StringIO()):
                result={'phase':'stability','status':'RUNNING'}
                blocks.run_stability(SimpleNamespace(features=root,blocks_dir=block_out,states_dir=states_out,output=stability_out),result)
            selection=json.loads((stability_out/'cv_selection.json').read_text())
            self.assertFalse(selection['valid_used_for_selection'])
            self.assertEqual(len(result['variants']),120)
            self.assertEqual(len(result['frozen_epsilon0']),24)
            self.assertEqual(len(result['conditional_increment_by_state']),120)
            self.assertTrue(result['valid_opened'])
            self.assertIsInstance(result['five_epsilon_summary']['raw/p_h_all_only']['det_valid_msle'],float)
            self.assertIn('refit_epsilon0_to_4',result['five_epsilon_summary']['raw/p_h_all_only'])
            with np.load(stability_out/'valid_predictions.npz',allow_pickle=False) as saved:
                self.assertIn('raw__p_h_all_only__1',saved.files)
            altered=dict(state_manifest)
            altered['state_id_order']={'train':['wrong',*train['raw_cascade_id'][1:].tolist()],
                'valid':valid['raw_cascade_id'].tolist()}
            ext.write_json(states_out/'diagnostic_report.json',altered)
            rejected=root/'bad_id';rejected.mkdir()
            with patch.object(blocks,'validate_feature_lineage',side_effect=lineage),\
                 patch.object(blocks,'load_split',side_effect=lambda *_:train),\
                 self.assertRaisesRegex(ValueError,'States train ID order mismatch'):
                blocks.run_stability(SimpleNamespace(features=root,blocks_dir=block_out,states_dir=states_out,output=rejected),{})
            ext.write_json(states_out/'diagnostic_report.json',state_manifest)
            state_path=states_out/'train_p_state_1.npz';state_path.write_bytes(state_path.read_bytes()+b'tamper')
            rejected_hash=root/'bad_hash';rejected_hash.mkdir()
            with patch.object(blocks,'validate_feature_lineage',side_effect=lineage),\
                 patch.object(blocks,'load_split',side_effect=lambda *_:train),\
                 self.assertRaisesRegex(ValueError,'Train state file hash mismatch'):
                blocks.run_stability(SimpleNamespace(features=root,blocks_dir=block_out,states_dir=states_out,output=rejected_hash),{})

    def test_output_inside_feature_run_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            feature_run=Path(temp)/'feature_run';feature_run.mkdir()
            features=feature_run/'features';features.mkdir()
            with self.assertRaisesRegex(ValueError,'Output overlaps an input directory'):
                ext.fresh_directory(feature_run/'new_stage',(features,feature_run))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch','torchdiffeq','torch_geometric')),
                     'requires full source neural runtime')
class FrozenStateRuntimeTests(unittest.TestCase):
    def test_fixed_prior_noise_formula_and_pq_shared_draw(self):
        import torch
        from training.engine import fixed_prior_noise
        ids=['a','b']
        eps_p=fixed_prior_noise(ids,64,7,torch.device('cpu'),sample_index=3)
        eps_q=fixed_prior_noise(ids,64,7,torch.device('cpu'),sample_index=3)
        torch.testing.assert_close(eps_p,eps_q,rtol=0,atol=0)
        mu=torch.ones_like(eps_p);scale=torch.full_like(eps_p,.5)
        actual=mu+scale*eps_p
        np.testing.assert_allclose(actual.numpy(),mu.numpy()+scale.numpy()*eps_q.numpy(),rtol=0,atol=0)

    def test_state_features_det_skips_noise_and_draw_uses_cached_mu_scale(self):
        import torch
        class ToyHead:
            def __init__(self):self.seen=[]
            def _solve(self,z):
                self.seen.append(z.detach().cpu().numpy().copy())
                h=z[:,None,:].expand(-1,8,-1).contiguous()
                logs=torch.zeros((len(z),8),dtype=z.dtype,device=z.device)
                return {'latent_trajectory':h,'log_cumulative':logs}
            def readout(self,c,logs):return torch.ones(len(c),dtype=c.dtype,device=c.device)
        a=arrays(2);head=ToyHead()
        with patch.object(blocks,'state_draws',side_effect=AssertionError('det must not sample')):
            result=blocks._state_features(head,a,'p',-1)
        np.testing.assert_array_equal(head.seen[0],a['p_mu'])
        head=ToyHead()
        with patch.object(blocks,'state_draws',return_value=np.full((2,64),2.,dtype=np.float32)) as draw:
            blocks._state_features(head,a,'q',4)
        np.testing.assert_allclose(head.seen[0],a['q_mu']+a['q_scale']*2.)
        draw.assert_called_once()


if __name__=='__main__': unittest.main()
