# EduPredict - Student Performance Prediction

مشروع تنبؤ بأداء الطلاب باستخدام Python + Machine Learning.

## المدخلات
- متوسط الدرجات (0-100)
- ساعات المذاكرة أسبوعيًا (0-60)
- نسبة الحضور (0-100%)

## المخرجات
- المستوى المتوقع: Excellent / Good / Average / At Risk
- نسبة الثقة + احتمال كل مستوى
- تفسير تأثير كل عامل على النتيجة
- نصائح مخصصة

## النماذج
- Logistic Regression (مع StandardScaler)
- Decision Tree (ضبط max_depth عن طريق GridSearchCV)

## التشغيل
```bash
pip install -r requirements.txt
python train_model.py        # اختياري: التطبيق بيدرّب تلقائيًا لو الموديل مش موجود
streamlit run app.py
```

## هيكل المشروع
```
student_performance/
├── app.py             # الواجهة (Streamlit) - عربي/English
├── train_model.py     # توليد البيانات + تدريب + تقييم
├── requirements.txt
└── models/            # بيتولد تلقائيًا (models.joblib, metrics.json, dataset.csv)
```

## ملاحظة
البيانات اصطناعية (synthetic) لأغراض تعليمية. يمكنك استبدال `generate_data()` في
`train_model.py` بقراءة ملف CSV حقيقي بنفس الأعمدة.
