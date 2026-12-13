
import streamlit as st
import pandas as pd


# ==================================================
# MEDICAL INFORMATION DATABASE
# Educational information only - not medical advice
# ==================================================

MEDICAL_INFO = {
    "Atelectasis": {
        "title_ar": "انخماص الرئة",
        "meaning": (
            "A condition where part of the lung does not fully expand."
        ),
        "meaning_ar": (
            "حالة يحدث فيها عدم تمدد جزء من أنسجة الرئة بالشكل الطبيعي."
        ),
        "severity": (
            "Its importance depends on the size of the affected area "
            "and the underlying cause."
        ),
        "severity_ar": (
            "درجة أهميتها بتختلف حسب حجم الجزء المتأثر والسبب."
        ),
        "action": (
            "A doctor should review the X-ray and determine the cause. "
            "Treatment depends on the medical evaluation."
        ),
        "action_ar": (
            "يجب مراجعة طبيب لتقييم الأشعة وتحديد السبب، "
            "لأن التعامل مع الحالة يعتمد على التقييم الطبي."
        )
    },

    "Effusion": {
        "title_ar": "ارتشاح حول الرئة",
        "meaning": (
            "Fluid may be present in the space around the lungs."
        ),
        "meaning_ar": (
            "قد يشير إلى وجود سوائل في المساحة المحيطة بالرئة."
        ),
        "severity": (
            "Its significance depends on the amount of fluid and its cause."
        ),
        "severity_ar": (
            "الأهمية بتختلف حسب كمية السوائل والسبب وراء وجودها."
        ),
        "action": (
            "A doctor should assess the finding and decide whether "
            "additional tests are needed."
        ),
        "action_ar": (
            "يجب مراجعة الطبيب لتقييم النتيجة وتحديد إذا كانت هناك "
            "حاجة لفحوصات إضافية."
        )
    },

    "Pneumothorax": {
        "title_ar": "استرواح الصدر",
        "meaning": (
            "Air may be present in the space between the lung and "
            "the chest wall."
        ),
        "meaning_ar": (
            "قد يشير إلى وجود هواء في المساحة بين الرئة وجدار الصدر."
        ),
        "severity": (
            "This can be serious and needs prompt medical assessment."
        ),
        "severity_ar": (
            "قد تكون الحالة خطيرة وتحتاج إلى تقييم طبي عاجل."
        ),
        "action": (
            "Seek urgent medical assessment if this is suspected. "
            "Do not rely on an AI result to decide what to do."
        ),
        "action_ar": (
            "يجب طلب تقييم طبي عاجل عند الاشتباه في الحالة، "
            "ولا تعتمد على نتيجة الذكاء الاصطناعي لاتخاذ القرار."
        )
    },

    "Cardiomegaly": {
        "title_ar": "تضخم القلب",
        "meaning": (
            "The heart appears larger than expected on the X-ray."
        ),
        "meaning_ar": (
            "يبدو حجم القلب أكبر من المعتاد في صورة الأشعة."
        ),
        "severity": (
            "An enlarged appearance does not identify the cause by itself "
            "and needs clinical evaluation."
        ),
        "severity_ar": (
            "ظهور القلب بحجم أكبر لا يحدد السبب وحده، ويحتاج إلى تقييم طبي."
        ),
        "action": (
            "Consult a doctor. Depending on the case, further tests "
            "such as an echocardiogram may be considered."
        ),
        "action_ar": (
            "يُفضل مراجعة الطبيب، وقد يطلب فحوصات إضافية مثل الإيكو "
            "حسب الحالة."
        )
    },

    "Pneumonia": {
        "title_ar": "الالتهاب الرئوي",
        "meaning": (
            "An infection that causes inflammation in the lung tissue."
        ),
        "meaning_ar": (
            "عدوى تسبب التهابًا في أنسجة الرئة."
        ),
        "severity": (
            "Severity varies depending on the cause and the person's "
            "overall health."
        ),
        "severity_ar": (
            "تختلف شدة الحالة حسب السبب والحالة الصحية العامة للشخص."
        ),
        "action": (
            "A healthcare professional should evaluate the symptoms "
            "and X-ray before deciding on treatment."
        ),
        "action_ar": (
            "يجب أن يقيّم الطبيب الأعراض والأشعة قبل تحديد العلاج المناسب."
        )
    }
}


# ==================================================
# REPORT GENERATOR
# ==================================================

def render_medical_report(report_df):

    st.markdown("---")
    st.subheader("🩺 Medical Report")
    st.caption(
        "Simple educational explanations based on the model predictions."
    )

    if report_df is None or report_df.empty:
        st.info("No analysis results are available.")
        return

    # Normalize column names
    columns = {
        str(col).strip().lower().replace("_", " ").replace("-", " "): col
        for col in report_df.columns
    }

    def find_column(choices):
        for choice in choices:
            if choice in columns:
                return columns[choice]
        return None

    class_col = find_column([
        "class", "disease", "condition", "label", "finding"
    ])

    prediction_col = find_column([
        "prediction", "predicted label", "status", "result"
    ])

    if class_col is None or prediction_col is None:
        st.error(
            "Could not identify the class and prediction columns "
            "in the report DataFrame."
        )
        st.write("Available columns:", list(report_df.columns))
        return

    # Identify positive predictions
    positive_classes = []

    for _, row in report_df.iterrows():

        class_name = str(row[class_col]).strip()
        prediction = str(row[prediction_col]).strip().lower()

        if prediction in ["positive", "1", "true"]:
            if class_name in MEDICAL_INFO:
                positive_classes.append(class_name)

    # No positive predictions
    if not positive_classes:

        st.info(
            "No positive predictions were produced by the model."
        )

        st.warning(
            "A negative AI result does not rule out a medical condition. "
            "The model may miss findings. Consult a healthcare professional "
            "if there are symptoms or concerns."
        )

        return

    st.write(
        f"The model produced {len(positive_classes)} positive "
        "prediction(s):"
    )

    # Display each positive condition
    for index, class_name in enumerate(positive_classes, start=1):

        info = MEDICAL_INFO[class_name]

        with st.container(border=True):

            st.markdown(f"### {index}. {class_name}")

            st.markdown(
                f"**Arabic name:** {info['title_ar']}"
            )

            st.markdown("**What does it mean?**")
            st.write(info["meaning"])
            st.write(info["meaning_ar"])

            st.markdown("**How serious can it be?**")
            st.write(info["severity"])
            st.write(info["severity_ar"])

            st.markdown("**What should the patient do?**")
            st.write(info["action"])
            st.write(info["action_ar"])

    # Important disclaimer
    st.markdown("---")

    st.warning(
        """
        **Important Medical Disclaimer**

        This report is generated from AI model predictions for educational
        purposes only. A positive prediction does not confirm a disease,
        and a negative prediction does not rule one out.

        It is not a medical diagnosis and must not be used to choose,
        start, or stop treatment. A qualified healthcare professional
        must interpret the X-ray and the patient's clinical condition.
        """
    )
