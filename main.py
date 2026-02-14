from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

hr_app = FastAPI()

roles = ['Human Resources', 'Laboratory Technician', 'Manager', 'Manufacturing Director', 'Research Director', 'Research Scientist', 'Sales Executive', 'Sales Representative']


class Employee(BaseModel):
    OverTime: str
    MonthlyIncome: float
    DistanceFromHome: float
    JobSatisfaction: float
    Age: int
    EnvironmentSatisfaction: float
    YearsAtCompany: float
    WorkLifeBalance: float
    JobRole: str




@hr_app.post('/predict')
async def check_employee(employee: Employee):
    person_dict = employee.dict()

    new_over = person_dict.pop('OverTime')
    over1_0 = [
        1 if new_over == 'Yes' else 0
    ]

    new_job = person_dict.pop('JobRole')
    job1_0 = [1 if new_job == i else 0 for i in roles]

    new_person = list(person_dict.values()) + over1_0 + job1_0
    scaled_data = scaler.transform([new_person])
    pred = model.predict(scaled_data)[0]

    return {'class': int(pred)}

if __name__ == '__main__':
    uvicorn.run(hr_app, host='127.0.0.1', port=8000)
