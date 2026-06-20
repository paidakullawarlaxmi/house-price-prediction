import pandas as pd

data = {
    "Area":[1000,1500,2000,2500],
    "Bedrooms":[2,3,4,5],
    "Price":[20,30,40,50]
}

df = pd.DataFrame(data)

print(df)

print("\nAverage Area:", df["Area"].mean())

print("Highest Price:", df["Price"].max())

print("Lowest Price:", df["Price"].min())

print("Dataset Shape:", df.shape)