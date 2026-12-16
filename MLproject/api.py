import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Laptop Prediction API")

reg_artifacts = joblib.load("models/regression.joblib")
clf_artifacts = joblib.load("models/classification.joblib")


# =========================== Regression ===========================

class RegressionRequest(BaseModel):
    Age: float = Field(gt=0, allow_inf_nan=False)
    RAM: float = Field(gt=0, allow_inf_nan=False)
    Storage: float = Field(gt=0, allow_inf_nan=False)
    CPU_Score: float = Field(gt=0, le=10, allow_inf_nan=False)

class RegressionResponse(BaseModel):
    price: float


@app.post("/predict/regression", response_model=RegressionResponse)
def predict_regression(laptop: RegressionRequest):
    row = [
        laptop.Age,
        laptop.RAM,
        laptop.Storage,
        laptop.CPU_Score,
    ]
    scaled = reg_artifacts["scaler"].transform([row])
    prediction = reg_artifacts["model"].predict(scaled)[0]
    return RegressionResponse(price=round(float(prediction), 2))


# ========================== Classification ========================

class ClassificationRequest(BaseModel):
    RAM: float = Field(gt=0, allow_inf_nan=False)
    Storage: float = Field(gt=0, allow_inf_nan=False)
    CPU_Score: float = Field(gt=0, le=10, allow_inf_nan=False)
    Battery: float = Field(gt=0, le=10, allow_inf_nan=False)
    Screen_Size: float = Field(gt=0, allow_inf_nan=False)
    Weight: float = Field(gt=0, allow_inf_nan=False)
    Price: float = Field(gt=0, allow_inf_nan=False)

class ClassificationResponse(BaseModel):
    performance: str
    probability_good: float


@app.post("/predict/classification", response_model=ClassificationResponse)
def predict_classification(laptop: ClassificationRequest):
    row = [
        laptop.RAM,
        laptop.Storage,
        laptop.CPU_Score,
        laptop.Battery,
        laptop.Screen_Size,
        laptop.Weight,
        laptop.Price,
    ]
    scaled = clf_artifacts["scaler"].transform([row])
    model = clf_artifacts["model"]
    label = model.predict(scaled)[0]

    prob = float(model.pass_probability(scaled, model.w, model.b)[0])

    return ClassificationResponse(
        performance="Good" if label == 1 else "Bad",
        probability_good=round(prob, 4),
    )