from dataclasses import dataclass, field
from typing import List


@dataclass
class Control:
    id: str
    category: str
    title: str
    description: str
    keywords: List[str] = field(default_factory=list)


SOC2_CONTROLS: List[Control] = [
    # ── CC6: Logical & Physical Access Controls ──────────────────────────────
    Control(
        id="CC6.1",
        category="CC6",
        title="Logical Access Security",
        description=(
            "The entity implements logical access security software, infrastructure, "
            "and architectures over protected information assets to protect them from "
            "security events to meet the entity's objectives."
        ),
        keywords=[
            "access control", "authentication", "authorization",
            "identity management", "IAM", "MFA", "multi-factor authentication",
            "single sign-on", "SSO", "access policy",
        ],
    ),
    Control(
        id="CC6.2",
        category="CC6",
        title="User Registration and Credential Management",
        description=(
            "Prior to issuing system credentials and granting system access, the entity "
            "registers and authorizes new internal and external users whose access is "
            "administered by the entity. The entity removes access when it is no longer needed."
        ),
        keywords=[
            "user provisioning", "onboarding", "offboarding", "credentials",
            "password policy", "access request", "user registration",
            "deprovisioning", "account lifecycle",
        ],
    ),
    Control(
        id="CC6.3",
        category="CC6",
        title="Role-Based Access Control",
        description=(
            "The entity authorizes, modifies, or removes access to data, software, functions, "
            "and other protected information assets based on roles, responsibilities, or the "
            "system design and changes, giving consideration to the concepts of least privilege "
            "and segregation of duties."
        ),
        keywords=[
            "RBAC", "role-based", "least privilege", "segregation of duties",
            "access review", "permission", "privilege management",
            "role assignment", "access matrix",
        ],
    ),
    Control(
        id="CC6.6",
        category="CC6",
        title="External Threat Restrictions",
        description=(
            "The entity implements logical access security measures to protect against "
            "threats from sources outside its system boundaries."
        ),
        keywords=[
            "firewall", "network security", "perimeter security", "VPN",
            "intrusion detection", "IDS", "IPS", "external access",
            "DMZ", "network segmentation", "remote access",
        ],
    ),
    Control(
        id="CC6.7",
        category="CC6",
        title="Data Transmission and Encryption",
        description=(
            "The entity restricts the transmission, movement, and removal of information "
            "to authorized internal and external users and processes, and protects it "
            "during transmission, movement, or removal using encryption."
        ),
        keywords=[
            "encryption", "TLS", "SSL", "HTTPS", "data in transit", "data at rest",
            "cryptography", "AES", "key management", "encrypted",
        ],
    ),

    # ── CC7: System Operations ───────────────────────────────────────────────
    Control(
        id="CC7.1",
        category="CC7",
        title="Vulnerability Management",
        description=(
            "To meet its objectives, the entity uses detection and monitoring procedures "
            "to identify changes to configurations that result in the introduction of new "
            "vulnerabilities, and uses a defined process to identify and evaluate threats "
            "from known vulnerabilities."
        ),
        keywords=[
            "vulnerability", "patch management", "security scanning", "CVE",
            "penetration testing", "pen test", "security assessment",
            "vulnerability scan", "remediation", "patching",
        ],
    ),
    Control(
        id="CC7.2",
        category="CC7",
        title="Infrastructure and Security Monitoring",
        description=(
            "The entity monitors system components and the operation of those components "
            "for anomalies that are indicative of malicious acts, natural disasters, and "
            "errors affecting the entity's ability to meet its objectives; performance is "
            "monitored and evaluated."
        ),
        keywords=[
            "monitoring", "logging", "SIEM", "alerts", "anomaly detection",
            "audit logs", "log management", "observability", "metrics",
            "security monitoring", "event logging",
        ],
    ),
    Control(
        id="CC7.3",
        category="CC7",
        title="Security Event Evaluation",
        description=(
            "The entity evaluates security events to determine whether they could or have "
            "resulted in a failure of the entity to meet its objectives and, if so, takes "
            "actions to prevent or address such failures."
        ),
        keywords=[
            "security event", "event evaluation", "threat assessment",
            "security review", "incident identification", "alert triage",
            "security analysis", "threat intelligence",
        ],
    ),
    Control(
        id="CC7.4",
        category="CC7",
        title="Incident Response",
        description=(
            "The entity responds to identified security incidents by executing a defined "
            "incident response program to understand, contain, remediate, and communicate "
            "security incidents, as well as activities to prevent future incidents."
        ),
        keywords=[
            "incident response", "incident management", "breach", "IRP",
            "incident response plan", "escalation", "severity", "triage",
            "containment", "remediation", "post-mortem", "lessons learned",
        ],
    ),

    # ── CC8: Change Management ───────────────────────────────────────────────
    Control(
        id="CC8.1",
        category="CC8",
        title="Change Management",
        description=(
            "The entity authorizes, designs, develops or acquires, configures, documents, "
            "tests, approves, and implements changes to infrastructure, data, software, and "
            "procedures to meet its change management objectives."
        ),
        keywords=[
            "change management", "change control", "change request", "deployment",
            "release management", "testing", "UAT", "approval workflow",
            "SDLC", "CI/CD", "code review", "rollback",
        ],
    ),
]
