from flask import Flask, request,render_template
import numpy as np
import joblib

model=joblib.load("Assignment.pkl")
label_encoders=joblib.load("encoder.pkl")
app=Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")
									
@app.route("/predict",methods=["POST","GET"])
def predict():
    step=request.form["step"]
    type=request.form["type"]
    amount=float(request.form["amount"])
    nameOrig=request.form["nameOrig"]
    oldbalanceOrg=float(request.form["oldbalanceOrg"])
    newbalanceOrig=float(request.form["newbalanceOrig"])
    nameDest=request.form["nameDest"]
    oldbalanceDest=float(request.form["oldbalanceDest"])
    newbalanceDest=float(request.form["newbalanceDest"])

    type=label_encoders["type"].transform([type])[0]
    nameOrig=label_encoders["nameOrig"].transform([nameOrig])[0]
    nameDest=label_encoders["nameDest"].transform([nameDest])[0]

    input_data=np.array([[step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,
                          oldbalanceDest,newbalanceDest]])
    

    prediction=model.predict(input_data)[0]
    if prediction==1:
        result="Fraudulant"
    else:
        result="Legitimiate"

    return render_template("index.html",message=result)
if __name__=="__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

    
