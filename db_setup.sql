-- db_setup.sql
-- Run this script once to bootstrap the MySQL database for the
-- Real-Time Payment Scoring system.
--
-- Usage:
--   mysql -u root -p < db_setup.sql

-- 1. Create database if it does not exist
CREATE DATABASE IF NOT EXISTS payments
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE payments;

-- 2. Drop old table if it exists and recreate with the new schema
DROP TABLE IF EXISTS transactions;

CREATE TABLE transactions (
    id          BIGINT        AUTO_INCREMENT PRIMARY KEY,
    trans_num   VARCHAR(64)   NOT NULL              COMMENT 'Unique transaction number from source data',
    merchant    VARCHAR(255),
    category    VARCHAR(64),
    amt         DECIMAL(12,2)                       COMMENT 'Transaction amount',
    city        VARCHAR(128),
    state       VARCHAR(64),
    lat         DOUBLE                              COMMENT 'Cardholder latitude',
    `long`      DOUBLE                              COMMENT 'Cardholder longitude',
    city_pop    INT                                 COMMENT 'City population',
    job         VARCHAR(128),
    merch_lat   DOUBLE                              COMMENT 'Merchant latitude',
    merch_long  DOUBLE                              COMMENT 'Merchant longitude',
    fraud_score FLOAT         NOT NULL              COMMENT 'Fraud probability [0, 1]',
    is_fraud    TINYINT(1)    NOT NULL              COMMENT '1 = fraud, 0 = legitimate',
    scored_at   DATETIME      NOT NULL              COMMENT 'UTC timestamp of scoring',
    UNIQUE KEY uq_trans_num (trans_num),
    INDEX idx_scored_at (scored_at),
    INDEX idx_is_fraud  (is_fraud),
    INDEX idx_category  (category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
