"""Small CPU tests. Run with python -m unittest test_protocol -v after installing requirements."""
import unittest
from pathlib import Path
import numpy as np
import torch
from common import read
from final_protocol import ARMS,DEV,TEST,MAIN,SEED_IDS,matrix
from evaluate import edge_f1
from evaluate_style import paired
from generate_style import WeightPlan,conditions
from train_style import get_draws
from palette_check import hellinger
from review_order import order


class ProtocolTests(unittest.TestCase):
    def test_study_is_frozen(self):
        design=read("final/design.json")
        jobs=[]
        for part in ["dev","test","seeds"]:
            self.assertEqual([list(t) for t in matrix(part)],design["blocks"][part])
            jobs.extend(matrix(part))
        self.assertEqual(len(set(jobs)),205)
        self.assertFalse(set(DEV)&set(TEST))
        self.assertEqual(len(SEED_IDS),5)
        self.assertTrue(set(SEED_IDS)<=set(TEST))

    def test_scales(self):
        for tag,arm in ARMS.items():
            for n in [2,12,30]:
                with self.subTest(tag=tag,n=n):
                    w=np.array(arm.scales(n))
                    self.assertEqual(len(w),n)
                    self.assertAlmostEqual(w.mean(),arm.mean)
                    if arm.mode=="flat":
                        self.assertTrue((np.diff(w)==0).all())
                    else:
                        self.assertTrue((np.diff(w)*(1 if arm.mode=="up" else -1)>0).all())
                        self.assertAlmostEqual(w.min(),arm.mean*.5)
                        self.assertAlmostEqual(w.max(),arm.mean*1.5)
        with self.assertRaises(ValueError):
            ARMS["ip_up"].scales(1)

    def test_callback_no_shift(self):
        class FakeAttention:
            to_k_ip=True
            scale=[None]
        class FakeUNet:
            attn_processors={"attention":FakeAttention()}
            def modules(self):
                return []
        class FakePipeline:
            unet=FakeUNet()
            def set_ip_adapter_scale(self,value):
                self.unet.attn_processors["attention"].scale=[value]
        for tag in ["ip_06","ip_up","ip_down"]:
            p=FakePipeline()
            arm=ARMS[tag]
            plan=WeightPlan(p,arm,30)
            for k in range(30):
                plan.before_unet(None,None)
                plan.next_step(p,k,torch.tensor(958-33*k),{})
            self.assertEqual(plan.used,arm.scales())
            self.assertEqual(plan.ts,list(range(958,0,-33)))

    def test_batch_draws_independent_of_global_rng(self):
        a=list(get_draws(40))
        torch.rand(9)
        b=list(get_draws(40))
        for left,right in zip(a,b):
            self.assertEqual(left[0],right[0])
            for v,w in zip(left[1:],right[1:]):
                self.assertTrue(torch.equal(v,w))

    def test_stored_noise(self):
        p,edges,lat,ids=conditions(303818,17)
        self.assertEqual(tuple(lat.shape),(1,4,64,64))
        self.assertEqual(edges.size,(512,512))
        self.assertTrue(p.endswith(read("config.json")["style_prompt"]))
        self.assertEqual(len(ids["noise_sha256"]),64)
        self.assertTrue(torch.equal(lat,conditions(331352,17)[2]))
        self.assertFalse(torch.equal(lat,conditions(303818,29)[2]))

    def test_edges(self):
        z=np.zeros((11,11),np.uint8)
        a=z.copy()
        a[4,4]=255
        self.assertEqual(edge_f1(z,z),1)
        self.assertEqual(edge_f1(a,z),0)
        self.assertEqual(edge_f1(z,a),0)
        self.assertEqual(edge_f1(a,np.roll(a,(2,2),(0,1))),1)
        self.assertEqual(edge_f1(a,np.roll(a,3,axis=0)),0)
        b=a.copy()
        b[9,9]=255
        self.assertAlmostEqual(edge_f1(a,b),2/3)
        self.assertAlmostEqual(edge_f1(a,b),edge_f1(b,a))

    def test_hellinger(self):
        a=np.array([1.,0.])
        b=np.array([0.,1.])
        self.assertAlmostEqual(hellinger(a,a),0.)
        self.assertAlmostEqual(hellinger(a,b),1.)
        self.assertAlmostEqual(hellinger(a,b),hellinger(b,a))

    def test_clustering_and_filter(self):
        rows={}
        for i in (1,2):
            for s in (17,29,43):
                rows["a",i,s]={"dino_cosine":float(i==1),"filtered":i==1 and s==17}
                rows["b",i,s]={"dino_cosine":0.,"filtered":False}
        result=paired(rows,"a","b",[1,2],(17,29,43),valid_only=True)
        self.assertEqual(result["n"],2)
        self.assertAlmostEqual(result["mean"],.5)
        self.assertEqual(result["wins"],1)
        one=paired(rows,"a","b",[1,2],valid_only=True)
        self.assertEqual(one["n"],1)
        self.assertEqual(one["ci95"],[0.,0.])

    def test_review_order(self):
        for split,ids,tags in [("dev",DEV,ARMS),("test",TEST,MAIN)]:
            for i in ids:
                self.assertCountEqual(order(split,i),tags)
                self.assertEqual(order(split,i),order(split,i))
            self.assertGreater(len({tuple(order(split,i)) for i in ids}),1)


if __name__=="__main__":
    unittest.main()
