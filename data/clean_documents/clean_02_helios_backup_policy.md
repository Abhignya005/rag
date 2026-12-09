# Helios Cloud Corp - Database Backup Policy

Production relational databases at Helios Cloud Corp perform automated incremental snapshots every 6 hours and full encrypted backups daily at 02:00 UTC. Backup artifacts are replicated to an immutable secondary region using AES-256 encryption with a 35-day retention window.
