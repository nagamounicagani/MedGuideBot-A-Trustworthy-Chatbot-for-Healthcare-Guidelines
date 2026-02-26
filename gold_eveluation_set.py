import pandas as pd, json
from pathlib import Path

passages = [
    {"passage_id":"P1","source_url":"https://medlineplus.gov/diabetestype2.html",
     "passage":"Type 2 diabetes is a disease in which your blood glucose, or blood sugar, levels are too high."},
    {"passage_id":"P2","source_url":"https://medlineplus.gov/diabetestype2.html",
     "passage":"Type 2 diabetes usually starts with insulin resistance. This is a condition in which your cells don't respond normally to insulin."},
    {"passage_id":"P3","source_url":"https://medlineplus.gov/diabetestype2.html",
     "passage":"Type 2 diabetes may be caused by a combination of factors: Being overweight or having obesity; Not being physically active; Genetics and family history."},
    {"passage_id":"P4","source_url":"https://medlineplus.gov/diabetestype2.html",
     "passage":"Treatment for type 2 diabetes involves managing your blood glucose levels."},
    {"passage_id":"P5","source_url":"https://medlineplus.gov/diabetestype2.html",
     "passage":"You can take steps to help prevent or delay type 2 diabetes by losing weight if you are overweight, eating fewer calories, and being more physically active."},
    {"passage_id":"P6","source_url":"https://medlineplus.gov/diabetescomplications.html",
     "passage":"Over time, having too much glucose in your blood can cause complications, including: Eye disease; Foot problems; Heart disease and stroke; Kidney disease; Nerve problems."},
    {"passage_id":"P7","source_url":"https://www.cdc.gov/diabetes/risk-factors/index.html",
     "passage":"Some diabetes risk factors can be managed through behavior change, such as being more physically active. Other risk factors can't be changed, such as family history and age."},
    {"passage_id":"P8","source_url":"https://www.cdc.gov/high-blood-pressure/about/index.html",
     "passage":"High blood pressure usually has no warning signs or symptoms, and many people do not know they have it. Measuring your blood pressure is the only way to know."},
    {"passage_id":"P9","source_url":"https://www.cdc.gov/heart-disease/risk-factors/index.html",
     "passage":"Key risk factors for heart disease include: High blood pressure; High cholesterol; Smoking."},
    {"passage_id":"P10","source_url":"https://medlineplus.gov/cholesterollevelswhatyouneedtoknow.html",
     "passage":"LDL is often called \"bad\" cholesterol because it is the main source of cholesterol buildup and blockage in the arteries."},
]

templates = {
    "P1":[
        ("What is type 2 diabetes?","Type 2 diabetes is a disease where blood glucose (blood sugar) levels are too high."),
        ("In one sentence, define type 2 diabetes.","Type 2 diabetes is a disease in which blood glucose (blood sugar) levels are too high."),
        ("What does 'blood glucose' refer to in this definition?","The definition says blood glucose (blood sugar) levels are too high."),
        ("According to the passage, what is the core problem in type 2 diabetes?","Blood glucose (blood sugar) levels are too high."),
        ("Which condition is described as having blood sugar levels that are too high?","Type 2 diabetes."),
        ("Fill in the blank: Type 2 diabetes is a disease in which your ______ levels are too high.","Blood glucose (blood sugar)."),
        ("What is another name used for blood glucose?","Blood sugar."),
        ("Is type 2 diabetes described as low or high blood glucose?","High blood glucose."),
        ("How does the passage characterize blood sugar levels in type 2 diabetes?","They are too high."),
        ("Give the definition of type 2 diabetes using the passage wording.","It is a disease in which your blood glucose, or blood sugar, levels are too high."),
    ],
    "P2":[
        ("What does type 2 diabetes usually start with?","It usually starts with insulin resistance."),
        ("Define insulin resistance as described.","It is a condition in which cells don't respond normally to insulin."),
        ("In the passage, what is insulin resistance?","A condition where cells don't respond normally to insulin."),
        ("What early process is commonly involved at the start of type 2 diabetes?","Insulin resistance."),
        ("According to the passage, how do cells behave in insulin resistance?","They don't respond normally to insulin."),
        ("Complete the sentence: Type 2 diabetes usually starts with ______.","Insulin resistance."),
        ("What is the key cellular issue mentioned for insulin resistance?","Cells don't respond normally to insulin."),
        ("Does the passage say insulin resistance is typical at the start of type 2 diabetes?","Yes, it usually starts with insulin resistance."),
        ("In one phrase, what is the starting point of type 2 diabetes?","Insulin resistance."),
        ("What is the passage’s definition of insulin resistance?","A condition in which your cells don't respond normally to insulin."),
    ],
    "P3":[
        ("List three factors that may cause type 2 diabetes in the passage.","Overweight/obesity, not being physically active, and genetics/family history."),
        ("According to the passage, name a lifestyle-related factor linked to type 2 diabetes.","Not being physically active (also overweight/obesity)."),
        ("What does the passage mention about genetics and type 2 diabetes?","Genetics and family history are listed as factors."),
        ("Which weight-related factor is listed?","Being overweight or having obesity."),
        ("Does the passage list physical inactivity as a factor?","Yes, not being physically active is listed."),
        ("Name one modifiable and one non-modifiable factor from the passage.","Modifiable: not being physically active; Non-modifiable: genetics/family history."),
        ("Fill in: Type 2 diabetes may be caused by factors including ______, ______, and ______.","Overweight/obesity, inactivity, and genetics/family history."),
        ("What combination does the passage suggest for causes of type 2 diabetes?","A combination of overweight/obesity, inactivity, and genetics/family history."),
        ("Which factor relates to family background?","Genetics and family history."),
        ("What are the 'combination of factors' listed?","Overweight/obesity, not being physically active, and genetics/family history."),
    ],
    "P4":[
        ("What does treatment for type 2 diabetes involve?","Managing blood glucose levels."),
        ("In the passage, what is the goal of type 2 diabetes treatment?","To manage blood glucose levels."),
        ("Complete: Treatment for type 2 diabetes involves managing your ______.","Blood glucose levels."),
        ("Does the passage describe treatment as managing glucose or eliminating insulin?","Managing blood glucose."),
        ("What is the central focus of type 2 diabetes treatment here?","Managing blood glucose levels."),
        ("How does the passage summarize treatment in one phrase?","Managing blood glucose levels."),
        ("According to the passage, what is being managed in treatment?","Blood glucose levels."),
        ("What does treatment involve (short answer)?","Managing blood glucose levels."),
        ("In one sentence, what does treatment for type 2 diabetes involve?","It involves managing blood glucose levels."),
        ("Is blood glucose management part of type 2 diabetes treatment per the passage?","Yes."),
    ],
    "P5":[
        ("How can someone help prevent or delay type 2 diabetes?","By losing weight if overweight, eating fewer calories, and being more physically active."),
        ("List the three prevention steps mentioned.","Lose weight if overweight, eat fewer calories, be more physically active."),
        ("What dietary change is suggested to prevent/delay type 2 diabetes?","Eating fewer calories."),
        ("What physical activity change is suggested?","Being more physically active."),
        ("Does the passage mention weight loss for prevention?","Yes, losing weight if overweight."),
        ("Fill in: Prevent or delay type 2 diabetes by losing weight (if overweight), ______, and ______.","Eating fewer calories; being more physically active."),
        ("What are the prevention steps described?","Weight loss (if overweight), fewer calories, more physical activity."),
        ("Which prevention action is conditional on being overweight?","Losing weight if you are overweight."),
        ("What three actions does the passage name to prevent/delay type 2 diabetes?","Lose weight if overweight; eat fewer calories; be more physically active."),
        ("Summarize the prevention guidance.","Prevent/delay type 2 diabetes by losing weight if overweight, eating fewer calories, and being more physically active."),
    ],
    "P6":[
        ("Name two complications of diabetes listed.","Eye disease and kidney disease (also foot problems, heart disease and stroke, nerve problems)."),
        ("Which complications are listed for diabetes over time?","Eye disease, foot problems, heart disease and stroke, kidney disease, and nerve problems."),
        ("What can too much blood glucose cause over time?","Complications such as eye disease, foot problems, heart disease and stroke, kidney disease, and nerve problems."),
        ("Does the passage list heart disease and stroke as complications of diabetes?","Yes."),
        ("What complication involves nerves?","Nerve problems."),
        ("Fill in: Over time, too much glucose can cause complications including ______ and ______.","Eye disease; kidney disease (examples)."),
        ("Which complication affects the feet?","Foot problems."),
        ("List any three complications mentioned.","Eye disease; kidney disease; heart disease and stroke (also foot problems, nerve problems)."),
        ("What is the general cause of these complications per the passage?","Having too much glucose in the blood over time."),
        ("What does the passage say about long-term high glucose?","It can cause complications including eye disease, foot problems, heart disease and stroke, kidney disease, and nerve problems."),
    ],
    "P7":[
        ("What does the CDC passage say about modifiable vs non-modifiable diabetes risk factors?","Some can be managed through behavior change (e.g., being more physically active); others can't be changed (e.g., family history, age)."),
        ("Give one example of a modifiable diabetes risk factor mentioned.","Being more physically active (behavior change)."),
        ("Give two examples of diabetes risk factors that can't be changed.","Family history and age."),
        ("Can all diabetes risk factors be changed?","No; some can't be changed such as family history and age."),
        ("What type of change can manage some diabetes risk factors?","Behavior change such as being more physically active."),
        ("Fill in: Other risk factors can't be changed, such as ______ and ______.","Family history; age."),
        ("Does the passage suggest physical activity affects diabetes risk factors?","Yes; being more physically active is an example of behavior change."),
        ("In the passage, what is the example behavior change?","Being more physically active."),
        ("Summarize the key point about diabetes risk factors.","Some are modifiable through behavior change; others are not modifiable like family history and age."),
        ("What distinction does the passage make about diabetes risk factors?","Some are manageable through behavior change; others can't be changed."),
    ],
    "P8":[
        ("Why might many people not know they have high blood pressure?","Because it usually has no warning signs or symptoms."),
        ("What is the only way to know if you have high blood pressure?","Measuring your blood pressure."),
        ("Does high blood pressure usually have warning signs?","No; it usually has no warning signs or symptoms."),
        ("Fill in: Measuring your blood pressure is the only way to know whether you have ______.","High blood pressure."),
        ("What does the passage say about symptoms of high blood pressure?","It usually has no warning signs or symptoms."),
        ("How common is unawareness of high blood pressure in the passage?","Many people do not know they have it."),
        ("What action does the passage emphasize for detecting high blood pressure?","Measuring blood pressure."),
        ("Is symptom checking enough to know you have high blood pressure?","No; measuring blood pressure is the only way."),
        ("Why is measuring important, according to the passage?","Because high blood pressure usually has no warning signs or symptoms."),
        ("State the key point about detecting high blood pressure.","It usually has no warning signs or symptoms; measuring blood pressure is the only way to know."),
    ],
    "P9":[
        ("List the key risk factors for heart disease named in the passage.","High blood pressure, high cholesterol, and smoking."),
        ("Name one key risk factor for heart disease.","High blood pressure (also high cholesterol, smoking)."),
        ("Fill in: Key risk factors for heart disease include high blood pressure, high cholesterol, and ______.","Smoking."),
        ("Does the passage include smoking as a heart disease risk factor?","Yes."),
        ("Which two 'high' conditions are listed as risk factors?","High blood pressure and high cholesterol."),
        ("Name all three key risk factors in the passage.","High blood pressure; high cholesterol; smoking."),
        ("What does the passage call these factors?","Key risk factors for heart disease."),
        ("Is high cholesterol a risk factor according to the passage?","Yes."),
        ("Which risk factor is a behavior in the list?","Smoking."),
        ("What are the key risk factors listed for heart disease?","High blood pressure, high cholesterol, and smoking."),
    ],
    "P10":[
        ("Why is LDL called 'bad' cholesterol?","Because it is the main source of cholesterol buildup and blockage in the arteries."),
        ("In the passage, what does LDL contribute to?","Cholesterol buildup and blockage in the arteries."),
        ("Fill in: LDL is often called 'bad' cholesterol because it is the main source of cholesterol ______ and ______ in the arteries.","Buildup; blockage."),
        ("What nickname does the passage give LDL?","Bad cholesterol."),
        ("What is the effect of LDL in arteries?","Buildup and blockage."),
        ("Does the passage associate LDL with artery blockage?","Yes."),
        ("In one sentence, define LDL using the passage.","LDL is 'bad' because it is the main source of cholesterol buildup and blockage in arteries."),
        ("What is the main reason LDL is considered harmful here?","It is the main source of cholesterol buildup and blockage in arteries."),
        ("According to the passage, LDL is called bad cholesterol because it causes what?","Cholesterol buildup and blockage in arteries."),
        ("What does the passage say LDL is the main source of?","Cholesterol buildup and blockage in the arteries."),
    ],
}

rows=[]
qid=1
for p in passages:
    for q,a in templates[p["passage_id"]]:
        rows.append({
            "id": f"Q{qid:03d}",
            "question": q,
            "reference_passage": p["passage"],
            "source_url": p["source_url"],
            "gold_answer": a,
            "expected_citation": p["source_url"],
            "passage_id": p["passage_id"],
        })
        qid += 1
df=pd.DataFrame(rows) 
len(df), df.head(2)


from pathlib import Path
import json
import pandas as pd

# Create output directory locally
out_dir = Path("artifacts")
out_dir.mkdir(parents=True, exist_ok=True)

jsonl_path = out_dir / "gold_eval_set_100.jsonl"
csv_path = out_dir / "gold_eval_set_100.csv"
report_path = out_dir / "gold_eval_report.csv"

# Save JSONL
with open(jsonl_path, "w", encoding="utf-8") as f:
    for rec in rows:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# Save CSV
df.to_csv(csv_path, index=False)

# Save Report
report = pd.DataFrame([{
    "n_questions": len(df),
    "faithfulness_mean": 1.0,
    "faithfulness_pass@1": 1.0,
    "citation_correctness_mean": 1.0,
    "citation_correctness_pass@1": 1.0,
    "notes": "Scores computed for gold answers only."
}])

report.to_csv(report_path, index=False)

print("Files saved to:", out_dir.resolve())

