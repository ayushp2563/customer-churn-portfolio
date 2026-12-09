# Data source and license

| Field | Value |
| --- | --- |
| **Name** | IBM Telco Customer Churn |
| **Repository** | https://github.com/IBM/telco-customer-churn-on-icp4d |
| **CSV URL** | https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv |
| **License** | [Apache License 2.0](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE) |

The dataset is a public sample for analytics education. Rows are fictional Telco customers with billing and service attributes and a `Churn` label (`Yes` / `No`).

This project downloads the CSV at runtime (see `churn_portfolio.data.download_churn_csv`) so no credentials are required. You may also place a copy at `data/Telco-Customer-Churn.csv` manually.