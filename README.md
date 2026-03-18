# Comprehensive Aadhaar Data Analysis  
**Demographic • Enrolment • Biometric Updates**

## Project Overview
This project performs an end-to-end analytical study of **Aadhaar enrolment, demographic updates, and biometric updates** data to uncover patterns, trends, service gaps, and actionable insights.

The analysis focuses on:
- Temporal trends (daily, monthly, quarterly)
- Geographic concentration (state & district level)
- Age-group behavior
- Comparative patterns between enrolment and updates
- Identification of update gaps and service hotspots

This project is designed for **policy insights, system optimization, and decision support**, especially in large-scale identity systems like Aadhaar.

---

## Datasets Used
The analysis uses CSV files provided by UIDAI.

### 1. Demographic Updates
**Columns**
- `date`
- `state`
- `district`
- `pincode`
- `demo_age_5_17`
- `demo_age_17_`

### 2. Enrolment Data
**Columns**
- `date`
- `state`
- `district`
- `pincode`
- `age_0_5`
- `age_5_17`
- `age_18_greater`

### 3. Biometric Updates
**Columns**
- `date`
- `state`
- `district`
- `pincode`
- `bio_age_5_17`
- `bio_age_17_`

---

## Expected Folder Structure
```

project-root/
│
├── data/
│   ├── api_data_aadhar_enrolment/
│   │   └── api_data_aadhar_enrolment_*.csv
│   │
│   │── api_data_aadhar_demographic/
│   │   └── api_data_aadhar_demographic_*.csv
│   │
│   └── api_data_aadhar_biometric/
│       └── api_data_aadhar_biometric_*.csv
│
├── aadharanalysis.py
├── requirements.txt
├── README.md

````

---
## Installation

1. Clone the repository
bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

2. Create a virtual environment (recommended)

python -m venv venv
source venv/bin/activate   # Linux / Mac
venv\Scripts\activate      # Windows

3. Install dependencies

pip install -r requirements.txt

_______________________________________________________________

How to Run

python main.py

The script automatically:

* Loads multiple CSV files
* Cleans and preprocesses data
* Generates comparative and detailed visualizations
* Prints insights and strategic recommendations


Outputs Generated

The following files are saved automatically:

* `comparative_analysis.png`
* `demographic_updates_analysis.png`
* `enrolments_analysis.png`
* `biometric_updates_analysis.png`
* `update_behavior_analysis.png`
* `geographic_hotspots.png`


Author:-

Vir Bhadra
IT Engineering Student
India

License:-
This project is for **educational and analytical purposes only**.
