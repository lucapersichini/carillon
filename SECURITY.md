# Security policy

Carillon is experimental and has not undergone an independent security audit.
Only the latest `main` is maintained; there are no supported stable releases yet.
Use explicit authenticated peers in controlled environments. Sending intermediate
activations to another peer does not guarantee prompt privacy.

Do not put suspected vulnerabilities, credentials or sensitive traces in ordinary
issues or pull requests. Use GitHub's private vulnerability reporting when the
repository offers **Security > Advisories > Report a vulnerability**. If that
facility is unavailable, contact the maintainer privately using the contact on
the repository owner's GitHub profile to arrange a private channel before sharing
details. No response-time guarantee or bug bounty is offered.

Include affected revision, platform, minimal reproduction, expected impact and
proposed mitigation if known. Redact identities and secrets. Never test against
other people's machines or public services without authorization. Keep disclosure
private until a fix and release plan have been agreed.

