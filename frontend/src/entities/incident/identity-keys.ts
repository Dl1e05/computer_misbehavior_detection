// Not under ['incidents']: a refresh of the incident card must not read the names again, since
// the backend audits every read of a name. A name is read again only when its own
// identification changes (realtime identification.updated) or its status does (a new key).
export const identityKeys = {
  participant: (incidentId: string, participantId: string) =>
    ['identification', incidentId, participantId] as const,
  shown: (incidentId: string, participantId: string, status: string) =>
    [...identityKeys.participant(incidentId, participantId), status] as const,
}
