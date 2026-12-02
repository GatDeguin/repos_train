import unittest, tempfile, pathlib, zipfile
import train_data as d

class ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rows=d.read64()
    def test_full_index(self):
        self.assertEqual(len(self.rows),3200)
        self.assertEqual(d.validate(self.rows,"lsa64"),{"train":1920,"dev":640,"test":640})
    def test_explicit_ids_and_split(self):
        a=d.select(self.rows,"train",2,ids=["022_001_001","008_001_001"])
        self.assertEqual([x["id"] for x in a],["022_001_001","008_001_001"])
        with self.assertRaises(ValueError):d.select(self.rows,"train",2,ids=["022_009_001"])
    def test_seed(self):
        self.assertEqual(d.select(self.rows,"dev",8,42),d.select(self.rows,"dev",8,42))
    def test_query(self):
        a=d.select(self.rows,"train",4,query="MÚSICA")
        self.assertEqual(len(a),4);self.assertTrue(all(r["class_id"]==36 for r in a))
    def test_path(self):
        for bad in ("../x","a/b","..","https://a"):
            with self.assertRaises(ValueError): d.safe_id(bad)
        with self.assertRaises(ValueError): d.url_t("poses/0000/../a.pose","pose")
    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/"test.bin";d.save(p,b"abc")
            self.assertEqual(d.read_cached(p,lambda b:None),b"abc")
            p.write_bytes(b"def")
            with self.assertRaises(ValueError):d.read_cached(p,lambda b:None)
    def test_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/"raw.zip"
            with zipfile.ZipFile(p,"w") as z:z.writestr("nested/022_001_001.mp4",b"test")
            with zipfile.ZipFile(p) as z:self.assertEqual(list(d.zip_index(z)),["022_001_001"])
    def test_bad_binary(self):
        with self.assertRaises(ValueError):d.check_data(self.rows[0],"pose",b"not a numpy")
    def test_bad_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/"req.json";p.write_text('{"dataset":"lsa64","split":"all","kind":"pose","limit":2}',encoding="utf-8")
            with self.assertRaises(ValueError):d.run_batch(p,tmp)
if __name__=="__main__":unittest.main()
