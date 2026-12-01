# Security Incident Runbook — CONFIDENTIAL, IT admins only (Nimbus Tech Pvt. Ltd. — fictional company)

## Severity levels
SEV-1: customer data exposed or production down. SEV-2: internal system compromised. SEV-3: suspicious activity, no confirmed damage.

## First response
For a SEV-1 incident, the on-call IT admin must alert the CISO within 15 minutes and isolate affected servers from the network.

## Evidence
Do not power off affected machines. Take a disk snapshot first, then collect logs from the SIEM for the last 72 hours.

## Communication
Only the CISO and the Legal team may contact customers or regulators about an incident. Under Indian CERT-In rules, reportable incidents must be reported within 6 hours.
