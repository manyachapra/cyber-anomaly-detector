"""
Data generator for cybersecurity access logs.
Generates normal and anomalous access logs using Faker.
"""

import os
import random
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker

def generate_normal_log(fake, users, devices, user_profiles, current_time):
    """
    Generates a single normal log entry.
    """
    user_id = random.choice(users)
    country = user_profiles[user_id]['country']
    
    log = {
        'timestamp': current_time.strftime('%Y-%m-%d %H:%M:%S'),
        'user_id': user_id,
        'device_id': random.choice(devices),
        'ip_address': fake.ipv4(),
        'country': country,
        'city': fake.city(),
        'resource': random.choice(['email', 'dashboard', 'reports', 'calendar']),
        'login_status': random.choices(['Success', 'Failed'], weights=[0.95, 0.05])[0],
        'failed_attempts': random.randint(0, 2),
        'device_type': random.choice(['laptop', 'mobile', 'tablet', 'desktop']),
        'browser': random.choice(['Chrome', 'Firefox', 'Safari', 'Edge']),
        'os': random.choice(['Windows', 'macOS', 'Linux', 'iOS', 'Android']),
        'session_duration': random.randint(300, 7200),
        'hour_of_day': current_time.hour,
        'day_of_week': current_time.weekday(),
        'command_sequence': 'login,view,logout',
        'new_device': random.choices([0, 1], weights=[0.98, 0.02])[0],
        'vpn_used': random.choices([0, 1], weights=[0.8, 0.2])[0],
        'attack_type': 'Normal',
        'label': 0
    }
    return log

def generate_attack_log(fake, users, devices, attack_type, user_profiles, current_time):
    """
    Generates a single anomalous log entry based on the given attack type.
    """
    user_id = random.choice(users)
    
    log = {
        'timestamp': current_time.strftime('%Y-%m-%d %H:%M:%S'),
        'user_id': user_id,
        'device_id': random.choice(devices),
        'ip_address': fake.ipv4(),
        'country': user_profiles[user_id]['country'],
        'city': fake.city(),
        'resource': random.choice(['email', 'dashboard', 'reports', 'calendar']),
        'login_status': 'Failed',
        'failed_attempts': random.randint(0, 2),
        'device_type': random.choice(['laptop', 'mobile', 'tablet', 'desktop']),
        'browser': random.choice(['Chrome', 'Firefox', 'Safari', 'Edge']),
        'os': random.choice(['Windows', 'macOS', 'Linux', 'iOS', 'Android']),
        'session_duration': random.randint(300, 7200),
        'hour_of_day': current_time.hour,
        'day_of_week': current_time.weekday(),
        'command_sequence': 'login,view,logout',
        'new_device': 0,
        'vpn_used': random.choices([0, 1], weights=[0.8, 0.2])[0],
        'attack_type': attack_type,
        'label': 1
    }
    
    if attack_type == 'Brute Force':
        log['login_status'] = 'Failed'
        log['failed_attempts'] = random.randint(10, 50)
        log['session_duration'] = random.randint(0, 60)
        
    elif attack_type == 'Credential Stuffing':
        log['login_status'] = random.choice(['Success', 'Failed'])
        log['failed_attempts'] = random.randint(5, 20)
        
    elif attack_type == 'Impossible Travel':
        all_countries = ['USA', 'UK', 'Canada', 'Germany', 'France', 'Japan', 'China', 'India', 'Brazil', 'Australia']
        log['country'] = random.choice([c for c in all_countries if c != user_profiles[user_id]['country']])
        
    elif attack_type == 'Device Spoofing':
        log['new_device'] = 1
        log['resource'] = random.choice(['admin_panel', 'database'])
        
    elif attack_type == 'Lateral Movement':
        log['resource'] = random.choice(['admin_panel', 'database', 'ssh_server', 'firewall_config'])
        log['command_sequence'] = 'escalate,pivot,exfiltrate'
        log['login_status'] = 'Success'
        
    return log

def generate_dataset(n_samples=18000, anomaly_ratio=0.03, seed=42):
    """
    Generates a full dataset of access logs.
    """
    Faker.seed(seed)
    random.seed(seed)
    fake = Faker()
    
    users = [f'user_{i:04d}' for i in range(50)]
    devices = [f'dev_{i:05d}' for i in range(200)]
    
    all_countries = ['USA', 'UK', 'Canada', 'Germany', 'France', 'Japan', 'China', 'India', 'Brazil', 'Australia']
    user_profiles = {u: {'country': random.choice(all_countries)} for u in users}
    
    attack_types = ['Brute Force', 'Credential Stuffing', 'Impossible Travel', 'Device Spoofing', 'Lateral Movement']
    
    logs = []
    current_time = datetime.now() - timedelta(days=30)
    
    for i in range(n_samples):
        # advance time
        current_time += timedelta(seconds=random.randint(10, 300))
        
        if random.random() < anomaly_ratio:
            attack_type = random.choice(attack_types)
            log = generate_attack_log(fake, users, devices, attack_type, user_profiles, current_time)
        else:
            log = generate_normal_log(fake, users, devices, user_profiles, current_time)
            
        logs.append(log)
        
    df = pd.DataFrame(logs)
    return df

def save_dataset(df, path):
    """
    Saves the dataset to a CSV file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Dataset saved to {path}")

if __name__ == '__main__':
    df = generate_dataset()
    save_path = os.path.join(
        '/Users/lenovo/Desktop/vsCode/Behavioral Anomaly Detection/cyber-anomaly-detector',
        'data/raw/access_logs.csv'
    )
    save_dataset(df, save_path)
