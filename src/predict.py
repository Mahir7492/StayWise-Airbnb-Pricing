"""Predict the nightly price for a new listing using the registered champion."""
import argparse
import pandas as pd

def main():
    import mlflow
    import mlflow.sklearn
    parser=argparse.ArgumentParser()
    parser.add_argument("--tracking-uri",default="sqlite:///mlflow.db")
    args=parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    model=mlflow.sklearn.load_model("models:/StayWiseAirbnbPrice@champion")
    listing=pd.DataFrame([{
        "neighbourhood_group":"Brooklyn","neighbourhood":"Williamsburg",
        "room_type":"Entire home/apt","latitude":40.714,"longitude":-73.961,
        "minimum_nights":2,"number_of_reviews":0,"last_review":"",
        "reviews_per_month":0.0,"calculated_host_listings_count":1,
        "availability_365":180,
    }])
    print(f"Estimated nightly price: ${max(0,float(model.predict(listing)[0])):,.2f} USD")
if __name__=="__main__":
    main()
