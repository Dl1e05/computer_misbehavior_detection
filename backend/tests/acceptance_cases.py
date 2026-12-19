"""The acceptance cases of SRS §17.2, by ID, with a short name of our own.

Each one is covered by at least one test tagged
@pytest.mark.acceptance("<ID>"), or is listed in ON_THE_STAND with what
checks it there instead. tests/test_acceptance_map.py holds the map to
this list; `uv run pytest -m acceptance` runs every tagged test, and
`uv run pytest -k T-INC-04` the tests of one case.
"""

CASES: dict[str, str] = {
    # Incidents
    "T-INC-01": "zone intrusion becomes a NEW incident with an alarm",
    "T-INC-02": "a fight suspicion nobody confirms ends NOT_CONFIRMED",
    "T-INC-03": "a fight the system confirms becomes NEW, critical, with an alarm",
    "T-INC-04": "a transition the table forbids is refused and audited",
    "T-INC-05": "closing without measures is refused",
    "T-INC-06": "a suspicion of another type than fight is refused",
    "T-INC-07": "a confirmation with no suspicion before it records both steps",
    "T-INC-08": "a fight sent as a detection is refused",
    # Timers
    "T-TMR-01": "a NEW incident left alone escalates to the head of security only",
    "T-TMR-02": "taking the incident in time cancels the escalation",
    "T-TMR-03": "a timer survives a restart and fires once",
    # Repeats
    "T-DED-01": "a repeat within the window joins the open incident",
    "T-DED-02": "a repeat after the window is a new incident",
    # Events
    "T-EV-01": "a malformed event is a dead letter and changes nothing",
    "T-EV-02": "the same event twice is processed once",
    "T-EV-03": "a face field in an event is a privacy violation, not stored",
    "T-EV-04": "an event of an unknown camera is refused",
    "T-EV-05": "a suspicion after its confirmation is refused",
    "T-EV-06": "one event ID with two payloads is a conflict",
    "T-TIME-01": "a skewed ML clock is noted, the event still processed",
    # Access control
    "T-AC-01": "the administrator gets no identification data",
    "T-AC-02": "the operator cannot confirm an identification",
    "T-AC-03": "no administrator route shows identification data",
    "T-AC-04": "the server checks the role, whatever the client claims",
    # Identification
    "T-ID-01": "no search for a suspicion or a dismissed incident",
    "T-ID-02": "a search for a confirmed incident gives a candidate or no match",
    "T-ID-03": "a participant of another incident is refused",
    "T-ID-04": "a person whose consent is revoked is never a candidate",
    "T-ID-05": "the head of security confirms a candidate",
    "T-ID-06": "a match triggers nothing by itself",
    "T-ID-07": "two close persons give no candidate",
    "T-ID-08": "vectors of another face model are not compared",
    "T-ID-09": "no usable face gives that state",
    "T-ID-10": "the face DB down: the search says so, the alarm still goes out",
    # Settings and Face DB
    "T-CFG-01": "no setting turns a restriction off",
    "T-CFG-02": "no Face DB person without a valid consent",
    # Audit
    "T-AU-01": "every view of a candidate is audited",
    "T-AU-02": "the app cannot change or delete the audit",
    "T-AU-03": "a status change and its audit entry are one transaction",
    # Archive
    "T-ARC-01": "a confirmed incident gets its clip, with the set window",
    "T-ARC-02": "a clip that cannot be made is unavailable, the incident usable",
    "T-ARC-03": "a suspicion nobody confirmed gets no clip",
    "T-ARC-04": "clip links: expired, changed, foreign or missing are refused",
    "T-ARC-05": "the alarm does not wait for the clip",
    "T-ARC-06": "the archive search filters",
    # Cameras and resilience
    "T-CAM-01": "a camera that stops is offline, its incidents kept",
    "T-RES-01": "a restart keeps statuses, timers and audit",
    "T-RES-02": "the face DB down during an alarm",
    "T-RES-03": "a crash after the commit, before the acknowledgement",
    "T-RES-04": "ML silent: analytics lost, nothing made up, incidents kept",
    "T-RES-05": "events sent while the backend is down arrive once",
    "T-RES-06": "the database down: no acknowledgement, 503, nothing half-done",
    # Security
    "T-SEC-01": "camera passwords never leave the server",
    "T-SEC-02": "every endpoint needs a login, but login and health",
    "T-SEC-03": "plain HTTP only redirects",
    # Load
    "T-NFR-01": "four cameras for 30 minutes, nothing dropped",
    "T-NFR-02": "alarm latency p50 and p95 over 30 incidents",
}

# Checked on the demo stand, not by a test in this suite: what checks it.
ON_THE_STAND: dict[str, str] = {
    "T-NFR-01": "python -m app.ops.load_drill send, then check, on a running stand",
    "T-NFR-02": "the load drill's check: alarm latency p50/p95 (app.ops.latency)",
}
