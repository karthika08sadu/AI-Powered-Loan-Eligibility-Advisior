from flask import Flask, render_template, request, send_file, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# ------------------------------------------------------------
# Load ML Model
# ------------------------------------------------------------
model = pickle.load(open('model.pkl', 'rb'))

# ------------------------------------------------------------
# Serve Image (home page image)
# ------------------------------------------------------------
@app.route('/loan1.png')
def serve_image():
    return send_file('loan1.png', mimetype='image/png')


# ------------------------------------------------------------
# Chatbot Questions
# ------------------------------------------------------------
QUESTIONS = [
    "What is your gender? (Male/Female)",
    "Are you married? (Yes/No)",
    "How many dependents do you have? (0/1/2/3+)",
    "What is your education level? (Graduate/Not Graduate)",
    "Are you self-employed? (Yes/No)",
    "What is your monthly applicant income?",
    "What is your monthly co-applicant income?",
    "What is the loan amount you are requesting?",
    "What is the loan term in days?",
    "What is your credit history score? (0-1000)",
    "What is the area? (Urban/Semiurban/Rural)"
]


# ------------------------------------------------------------
# Preprocessing Function
# ------------------------------------------------------------
def preprocess_data(gender, married, dependents, education, employed, credit, area,
                    ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term):

    male = 1 if gender.lower() == "male" else 0
    married_yes = 1 if married.lower() == "yes" else 0

    # Dependents (one-hot)
    if dependents == '1':
        dep1, dep2, dep3 = 1, 0, 0
    elif dependents == '2':
        dep1, dep2, dep3 = 0, 1, 0
    elif dependents == '3+':
        dep1, dep2, dep3 = 0, 0, 1
    else:
        dep1, dep2, dep3 = 0, 0, 0

    # Education
    not_graduate = 1 if education.lower() == "not graduate" else 0

    # Employment
    employed_yes = 1 if employed.lower() == "yes" else 0

    # Area
    semiurban = 1 if area.lower() == "semiurban" else 0
    urban = 1 if area.lower() == "urban" else 0

    # Logs
    ApplicantIncomeLog = np.log(float(ApplicantIncome) + 1)
    totalIncomeLog = np.log(float(ApplicantIncome) + float(CoapplicantIncome) + 1)
    LoanAmountLog = np.log(float(LoanAmount) + 1)
    Loan_Amount_TermLog = np.log(float(Loan_Amount_Term) + 1)

    # Credit Score
    credit_binary = 1 if 800 <= float(credit) <= 1000 else 0

    return [
        credit_binary, ApplicantIncomeLog, LoanAmountLog, Loan_Amount_TermLog,
        totalIncomeLog, male, married_yes, dep1, dep2, dep3,
        not_graduate, employed_yes, semiurban, urban
    ]


# ------------------------------------------------------------
# ROUTES (NO LOGIN SYSTEM)
# ------------------------------------------------------------

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        gender = request.form['gender']
        married = request.form['married']
        dependents = request.form['dependents']
        education = request.form['education']
        employed = request.form['employed']
        credit = float(request.form['credit'])
        area = request.form['area']
        ApplicantIncome = float(request.form['ApplicantIncome'])
        CoapplicantIncome = float(request.form['CoapplicantIncome'])
        LoanAmount = float(request.form['LoanAmount'])
        Loan_Amount_Term = float(request.form['Loan_Amount_Term'])

        features = preprocess_data(
            gender, married, dependents, education, employed, credit, area,
            ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term
        )

        prediction = model.predict([features])[0]
        prediction = "Yes" if prediction == "Y" else "No"

        return render_template("prediction.html", prediction_text=f"Loan status is {prediction}")

    return render_template("index.html")


@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html')


# ------------------------------------------------------------
# Chatbot Backend Messaging
# ------------------------------------------------------------
@app.route('/chatbot/message', methods=['POST'])
def chatbot_message():
    data = request.get_json()
    message = data.get('message', '').strip()
    step = data.get('step', -1)
    answers = data.get('answers', {})

    # First question
    if step == -1:
        if message.lower() == "yes":
            return jsonify({
                "response": f"Great! Let's start.\n{QUESTIONS[0]}",
                "step": 0,
                "answers": {}
            })
        else:
            return jsonify({
                "response": "Please type 'Yes' when you are ready.",
                "step": -1
            })

    # Save answer
    answers[str(step)] = message
    step += 1

    # Ask next question
    if step < len(QUESTIONS):
        return jsonify({
            "response": QUESTIONS[step],
            "step": step,
            "answers": answers
        })

    # All answers complete → Run prediction
    try:
        f = preprocess_data(
            answers['0'], answers['1'], answers['2'], answers['3'], answers['4'],
            answers['9'], answers['10'], answers['5'], answers['6'], answers['7'], answers['8']
        )

        pred = model.predict([f])[0]
        result = "🎉 You are eligible!" if pred == "Y" else "❌ You are not eligible."

        return jsonify({"response": result, "done": True})

    except Exception as e:
        return jsonify({"response": f"Error: {e}", "done": True})


# ------------------------------------------------------------
# Run App
# ------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)
