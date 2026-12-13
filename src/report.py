
import pandas as pd


def create_report(results):
    """
    Convert model predictions into a structured DataFrame.
    """
    report_df = pd.DataFrame(results)

    report_df["Prediction Score"] = (
        report_df["Prediction Score"].round(4)
    )

    return report_df


def create_summary(report_df):
    """
    Generate a summary of positive and negative predictions.
    """
    positive_diseases = report_df[
        report_df["Prediction Status"] == "Positive"
    ]["Disease"].tolist()

    negative_diseases = report_df[
        report_df["Prediction Status"] == "Negative"
    ]["Disease"].tolist()

    summary = {
        "Total Classes": len(report_df),
        "Positive Predictions": len(positive_diseases),
        "Negative Predictions": len(negative_diseases),
        "Positive Findings": ", ".join(positive_diseases),
        "Negative Findings": ", ".join(negative_diseases)
    }

    return pd.DataFrame([summary])


def export_report(report_df, summary_df):
    """
    Export report and summary as CSV files.
    """
    report_csv = report_df.to_csv(index=False).encode("utf-8-sig")
    summary_csv = summary_df.to_csv(index=False).encode("utf-8-sig")

    return report_csv, summary_csv
