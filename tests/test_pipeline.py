import unittest
from unittest.mock import patch, MagicMock
from io import BytesIO
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from src.data import parse_s3_uri, load_data, upload_data
from src.preprocess import RAW_FEATURES, FeatureBuilder, clean_rows, make_pipeline

class PipelineTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({
            "id":[1,2,3,3],"price":[100,0,140,160],
            "neighbourhood_group":["Brooklyn"]*4,"neighbourhood":["Williamsburg"]*4,
            "room_type":["Entire home/apt"]*4,"latitude":[40.71]*4,"longitude":[-73.96]*4,
            "minimum_nights":[2]*4,"number_of_reviews":[0,2,4,5],
            "last_review":[None,"2019-06-01","2019-07-01","2019-07-02"],
            "reviews_per_month":[None,1.,2.,3.],"calculated_host_listings_count":[1]*4,
            "availability_365":[100]*4})
    def test_s3_path(self):
        self.assertEqual(parse_s3_uri("s3://example/airbnb/raw_data/listings.csv"),
                         ("example","airbnb/raw_data/listings.csv"))
        with self.assertRaises(ValueError):
            parse_s3_uri("s3://example")
    @patch("boto3.client")
    def test_s3_get_object(self, client):
        fake = client.return_value
        fake.get_object.return_value = {"Body": BytesIO(b"id,price\n1,125\n")}
        data = load_data("s3://example/airbnb/raw_data/listings.csv")
        self.assertEqual(data.price.iloc[0], 125)
        fake.get_object.assert_called_once_with(Bucket="example", Key="airbnb/raw_data/listings.csv")
    @patch("boto3.client")
    def test_s3_upload(self, client):
        fake = client.return_value
        with TemporaryDirectory() as folder:
            path = Path(folder) / "file.csv"
            path.write_text("id,price\n1,125\n")
            fake.head_object.return_value = {"ContentLength": path.stat().st_size}
            upload_data(path, "s3://example/airbnb/raw_data/listings.csv")
            fake.upload_file.assert_called_once_with(str(path), "example",
                "airbnb/raw_data/listings.csv", ExtraArgs={"ContentType": "text/csv"})
    def test_clean(self):
        clean,audit=clean_rows(self.sample())
        self.assertEqual(len(clean),2)
        self.assertEqual(audit["duplicate_ids_removed"],1)
        self.assertEqual(audit["nonpositive_or_invalid_prices_removed"],1)
    def test_feature_engineering(self):
        x=FeatureBuilder().fit_transform(self.sample()[RAW_FEATURES])
        self.assertEqual(x.iloc[0]["reviews_per_month"],0.)
        self.assertEqual(x.iloc[0]["has_reviews"],0.)
        self.assertTrue(np.isnan(x.iloc[0]["days_since_review"]))
    def test_unseen_category(self):
        df,_=clean_rows(self.sample())
        pipe=make_pipeline(Ridge())
        pipe.fit(df[RAW_FEATURES],df.price)
        example=df[RAW_FEATURES].head(1).copy()
        example["neighbourhood"]="New neighbourhood"
        self.assertTrue(np.isfinite(pipe.predict(example)).all())

if __name__=="__main__":
    unittest.main()
