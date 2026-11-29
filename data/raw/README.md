# Raw data (not committed)

Download the three datasets and place the files exactly as below.
Raw data is ignored by git (see `.gitignore`); never commit it.

```
data/raw/
├── dunnhumby/
│   ├── transaction_data.csv      # required
│   └── product.csv               # only needed for --item-level commodity
├── tafeng/
│   └── ta_feng_all_months_merged.csv   # any single .csv in this folder works
└── hm/
    └── transactions_train.csv    # required (articles.csv / customers.csv not needed)
```

| Dataset | Source |
|---|---|
| Dunnhumby *The Complete Journey* | https://www.dunnhumby.com/source-files/ |
| Ta Feng | https://www.kaggle.com/datasets/chiranjivdas09/ta-feng-grocery-dataset |
| H&M Personalized Fashion | https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations |
