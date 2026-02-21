import os
import json
import time
import logging
import numpy as np
from kafka import KafkaProducer
from dotenv import load_dotenv
import pandas as pd

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("producer.log"), logging.StreamHandler()])

KAFKA_BOOTSTRAP = os.getenv('KAFKA_BOOTSTRAP')
KAFKA_TOPIC = os.getenv('KAFKA_TOPIC')
RETRY_SLEEP = int(os.getenv('RETRY_SLEEP', 3))

def get_producer():
    """Create and return a Kafka producer instance."""
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP.split(','),
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        api_version=(2, 0, 2)
    )
    return producer

def main():
    """Main function to run the Kafka producer."""
    producer = get_producer()

    # Load the real transaction data
    try:
        logging.info("Loading transaction data from 'fraud_data.csv'...")
        df = pd.read_csv('fraud_data.csv')
        logging.info("Transaction data loaded successfully.")
    except FileNotFoundError:
        logging.error("Error: 'fraud_data.csv' not found. Producer cannot send data.")
        return

    transaction_count = 0
    while True:
        try:
            # Select a random row from the dataframe
            transaction = df.sample(n=1).to_dict(orient='records')[0]
            
            # Ensure all values are native Python types for JSON serialization
            for key, value in transaction.items():
                if pd.isna(value):
                    transaction[key] = None
                elif isinstance(value, (np.integer, np.int64)):
                    transaction[key] = int(value)
                elif isinstance(value, (np.floating, np.float64)):
                    transaction[key] = float(value)

            logging.info(f"Sending transaction: {transaction['trans_num']}")
            
            producer.send(KAFKA_TOPIC, value=transaction)
            producer.flush() # Ensure message is sent
            
            transaction_count += 1
            time.sleep(1)  # Send one transaction per second

        except Exception as e:
            logging.error(f"An error occurred while sending message: {e}")
            # If sending fails, try to get a new producer connection
            producer.close()
            producer = get_producer()

if __name__ == "__main__":
    main()