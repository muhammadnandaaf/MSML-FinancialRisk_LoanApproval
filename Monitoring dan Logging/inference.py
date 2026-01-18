# Monitoring dan Logging/7.inference.py
import requests
import json
import time
import random

PREDICT_URL = 'http://localhost:5001/predict'

# HARUS SAMA PERSIS DENGAN EXPECTED_FEATURE_NAMES di app_serving.py
FEATURE_NAMES_FOR_INFERENCE = [
    'AnnualIncome', 'EmploymentStatus', 'EducationLevel', 'LoanDuration',
    'MaritalStatus', 'NumberOfDependents', 'HomeOwnershipStatus',
    'MonthlyDebtPayments', 'CreditCardUtilizationRate', 'NumberOfOpenCreditLines',
    'NumberOfCreditInquiries', 'BankruptcyHistory', 'LoanPurpose',
    'PreviousLoanDefaults', 'PaymentHistory', 'LengthOfCreditHistory',
    'TotalLiabilities', 'MonthlyIncome', 'UtilityBillsPaymentHistory',
    'JobTenure', 'NetWorth', 'BaseInterestRate', 'pc1_1', 'pc1_2',
    'pc2_1', 'pc2_2', 'pc2_3', 'pc3_1', 'pc3_2', 'pc3_3', 'pc4_1', 'pc4_2'
]

# Definisikan tipe data dan rentang yang wajar untuk setiap fitur
# Ini hanya contoh, Anda HARUS menyesuaikannya berdasarkan data asli Anda!
FEATURE_PROPERTIES = {
    'AnnualIncome': {'type': 'float', 'min': 20000, 'max': 200000},
    'EmploymentStatus': {'type': 'int', 'min': 0, 'max': 3}, # Asumsi sudah di-encode
    'EducationLevel': {'type': 'int', 'min': 0, 'max': 4},   # Asumsi sudah di-encode
    'LoanDuration': {'type': 'int', 'min': 6, 'max': 60},    # Dalam bulan
    'MaritalStatus': {'type': 'int', 'min': 0, 'max': 2},    # Asumsi sudah di-encode
    'NumberOfDependents': {'type': 'int', 'min': 0, 'max': 5},
    'HomeOwnershipStatus': {'type': 'int', 'min': 0, 'max': 2}, # Asumsi sudah di-encode
    'MonthlyDebtPayments': {'type': 'float', 'min': 0, 'max': 5000},
    'CreditCardUtilizationRate': {'type': 'float', 'min': 0.0, 'max': 1.0},
    'NumberOfOpenCreditLines': {'type': 'int', 'min': 0, 'max': 30},
    'NumberOfCreditInquiries': {'type': 'int', 'min': 0, 'max': 10},
    'BankruptcyHistory': {'type': 'int', 'min': 0, 'max': 1},    # Asumsi biner
    'LoanPurpose': {'type': 'int', 'min': 0, 'max': 5},      # Asumsi sudah di-encode
    'PreviousLoanDefaults': {'type': 'int', 'min': 0, 'max': 3},
    'PaymentHistory': {'type': 'int', 'min': 0, 'max': 2},       # Asumsi sudah di-encode
    'LengthOfCreditHistory': {'type': 'float', 'min': 0.5, 'max': 30}, # Dalam tahun
    'TotalLiabilities': {'type': 'float', 'min': 0, 'max': 500000},
    'MonthlyIncome': {'type': 'float', 'min': 1000, 'max': 20000},
    'UtilityBillsPaymentHistory': {'type': 'int', 'min': 0, 'max': 2}, # Asumsi sudah di-encode
    'JobTenure': {'type': 'float', 'min': 0, 'max': 40}, # Dalam tahun
    'NetWorth': {'type': 'float', 'min': -100000, 'max': 2000000},
    'BaseInterestRate': {'type': 'float', 'min': 0.01, 'max': 0.20},
    # Untuk Principal Components, rentang bisa bervariasi, contoh:
    'pc1_1': {'type': 'float', 'min': -5, 'max': 5}, 'pc1_2': {'type': 'float', 'min': -5, 'max': 5},
    'pc2_1': {'type': 'float', 'min': -5, 'max': 5}, 'pc2_2': {'type': 'float', 'min': -5, 'max': 5},
    'pc2_3': {'type': 'float', 'min': -5, 'max': 5},
    'pc3_1': {'type': 'float', 'min': -5, 'max': 5}, 'pc3_2': {'type': 'float', 'min': -5, 'max': 5},
    'pc3_3': {'type': 'float', 'min': -5, 'max': 5},
    'pc4_1': {'type': 'float', 'min': -5, 'max': 5}, 'pc4_2': {'type': 'float', 'min': -5, 'max': 5},
}


def generate_sample_data():
    data_dict = {}
    for feature_name in FEATURE_NAMES_FOR_INFERENCE:
        props = FEATURE_PROPERTIES.get(feature_name)
        if props:
            if props['type'] == 'float':
                data_dict[feature_name] = round(random.uniform(props['min'], props['max']), 4)
            elif props['type'] == 'int':
                data_dict[feature_name] = random.randint(props['min'], props['max'])
        else:
            # Fallback jika fitur tidak ada di FEATURE_PROPERTIES (seharusnya tidak terjadi)
            data_dict[feature_name] = random.uniform(0,1) 
    return data_dict

def send_requests(num_requests=100, delay_min=0.1, delay_max=0.5):
    print(f"Mengirim {num_requests} request ke {PREDICT_URL}...")
    for i in range(num_requests):
        sample_data_payload = generate_sample_data()
        try:
            response = requests.post(PREDICT_URL, json=sample_data_payload)
            # Cetak respons dari server untuk debugging jika perlu
            # print(f"Server response content: {response.text}") 
            response.raise_for_status() 
            print(f"Req {i+1}: Status {response.status_code}, Output: {response.json()}")
        except requests.exceptions.HTTPError as http_err:
            print(f"Req {i+1}: HTTP error - {http_err}. Response: {response.text}")
        except requests.exceptions.RequestException as e:
            print(f"Req {i+1}: Error - {e}")
        
        time.sleep(random.uniform(delay_min, delay_max))

if __name__ == "__main__":
    send_requests()
    print("Selesai mengirim request.")