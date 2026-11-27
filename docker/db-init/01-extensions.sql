-- Extensions for the application database and a separate database for the test suite.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE DATABASE support_test;
\c support_test
CREATE EXTENSION IF NOT EXISTS vector;
