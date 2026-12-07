# Project Phoenix - Internal Notes

## Overview
Project Phoenix is our internal code name for migrating the customer billing database to PostgreSQL 17. The project lead is Priya Sharma, and the backend architect is Rohan Verma.

## Key Deadlines
- Phase 1 (Schema Design): Completed on October 14.
- Phase 2 (Data Migration Script): Due November 28.
- Phase 3 (Production Cutover): Scheduled for December 19 at 2:00 AM IST.

## Important Rules
- Never run migration scripts on Fridays after 4:00 PM.
- The staging database password is stored in the "Vault-Alpha" group under the key name `db_stage_99`.
- All downtime alerts must be posted in the `#ops-phoenix` Slack channel at least 24 hours in advance.
