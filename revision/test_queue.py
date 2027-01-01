import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import study_queue as q


class QueueTests(unittest.TestCase):
    def test_plan(self):
        jobs = list(q.jobs())
        self.assertEqual(len(set(map(q.subpath,jobs))),56)
        self.assertEqual(sum(j[-1] for j in jobs),14650)
        self.assertEqual(jobs[0],("blip2","proxy","sensitivity",0,47))
        self.assertEqual([sum(j[2]==m for j in jobs) for m in
                          ("nsga2","random","sensitivity")],[24,24,8])

    def test_first_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = dict(pilots={"blip2":"fixture"})
            with patch.object(q,"OUT",root),patch.object(q,"preflight",return_value=plan),\
                 patch.object(q.sys,"argv",["queue","first"]),patch.object(q.subprocess,"run") as run,\
                 patch.object(q,"verify_saved") as verify:
                q.main()
                run.assert_called_once()
                verify.assert_called_once()
                self.assertNotIn("--balanced",run.call_args.args[0])
                folder = root/q.subpath(next(q.jobs()))
                folder.mkdir(parents=True)
                q.save(folder/"evaluations.json",dict(rows=[]))
                q.save(folder/"done.json",dict(archive_sha256=q.sha(folder/"evaluations.json")))
                q.main()
                run.assert_called_once()
                q.save(folder/"evaluations.json",dict(rows=[1]))
                with self.assertRaises(ValueError):
                    q.main()

    def test_candidate_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = root/"proxy.json"
            q.save(m,dict(images=[dict(id=i) for i in range(200)]))
            job = ("blip2","proxy","sensitivity",0,47)
            mask = "0"+"1"*31
            cfg = dict(blocks=32,method="sensitivity",seed=0,budget=47,context=dict(proxy_sha256=q.sha(m)))
            row = dict(mask=mask,cider=1.,drop=.01,seconds=3)
            q.save(root/"evaluations.json",dict(identity="mock",config=cfg,rows=[row]))
            (root/"candidates").mkdir()
            path = root/"candidates"/(mask+".json")
            doc = dict(mask=mask,cider=1.,sizes=dict(parameter_drop=.01),
                       records=[dict(image_id=i,caption="ok") for i in range(200)])
            q.save(path,doc)
            q.verify_saved(root,job,m)
            with self.assertRaises(ValueError):
                q.verify_saved(root,job,m,True)
            doc["records"].pop()
            q.save(path,doc)
            with self.assertRaises(ValueError):
                q.verify_saved(root,job,m)

class PilotChecks(unittest.TestCase):
    def fixture(self):
        return dict(images=32, pilot_manifest="ok", settings=dict(
            batch=16, images=32, generation=dict(num_beams=1),checkpoint=dict(depth=32),
            dtype="torch.float16",device="cuda:0",source_hashes={
                f:q.sha(q.BASE/f) for f in ("adapters.py","pilot.py","prepare.py")}))

    def test_report(self):
        data=self.fixture()
        self.assertEqual(q.pilot_issues("blip2",data,"ok"),[])
        data["settings"]["dtype"]="torch.float32"
        self.assertEqual(q.pilot_issues("blip2",data,"ok"),[])
        data["settings"]["source_hashes"]["pilot.py"]="bad"
        data["settings"]["batch"]=2
        self.assertEqual(len(q.pilot_issues("blip2",data,"other")),3)

    def test_incompatible(self):
        data=self.fixture()
        data["settings"]["dtype"]="torch.bfloat16"
        self.assertTrue(q.pilot_issues("blip2",data,"ok"))
