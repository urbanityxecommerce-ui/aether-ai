/**
 * Chat storage with two backends.
 *
 *  - `cloud`  — Firestore under users/{uid}/sessions when the project is ready.
 *  - `local`  — localStorage, used for guests and whenever Firestore is
 *               unavailable (database not created, rules missing, offline).
 *
 * The UI talks only to this module, so a broken Firebase setup can never
 * block sending a message or loading a chat.
 */

import {
  collection,
  db,
  deleteDoc,
  doc,
  getDocFromServer,
  onSnapshot,
  orderBy,
  query,
  serverTimestamp,
  setDoc,
  Timestamp,
  updateDoc,
} from '../firebase';

export type StorageMode = 'cloud' | 'local';

export interface StoredMessage {
  id: string;
  role: 'user' | 'bot';
  content: string;
  image?: string | null;
  timestamp?: Date | null;
}

export interface StoredSession {
  id: string;
  title: string;
  isPinned?: boolean;
  createdAt?: Date | null;
  lastUpdatedAt?: Date | null;
  userId?: string;
}

/* ----------------------------------------------------------- local store */

const SESSIONS_KEY = 'blackscorpio.sessions.v1';
const messagesKey = (sessionId: string) => `blackscorpio.messages.${sessionId}.v1`;

function readJSON<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function writeJSON(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (err) {
    console.warn('Could not persist chat data locally:', err);
  }
}

const sessionListeners = new Set<(rows: StoredSession[]) => void>();
const messageListeners = new Map<string, Set<(rows: StoredMessage[]) => void>>();

function readLocalSessions(): StoredSession[] {
  return readJSON<StoredSession[]>(SESSIONS_KEY, []);
}

function readLocalMessages(sessionId: string): StoredMessage[] {
  return readJSON<StoredMessage[]>(messagesKey(sessionId), []);
}

function emitSessions(): void {
  const rows = readLocalSessions();
  sessionListeners.forEach((listener) => {
    try {
      listener(rows);
    } catch (err) {
      console.warn('Session listener failed:', err);
    }
  });
}

function emitMessages(sessionId: string): void {
  const rows = readLocalMessages(sessionId);
  messageListeners.get(sessionId)?.forEach((listener) => {
    try {
      listener(rows);
    } catch (err) {
      console.warn('Message listener failed:', err);
    }
  });
}

/* ------------------------------------------------------------ detection */

/** Cloud storage is usable only when Firestore answers for this user. */
export async function detectStorageMode(uid: string | null): Promise<StorageMode> {
  if (!uid) return 'local';
  try {
    await getDocFromServer(doc(db, 'users', uid));
    return 'cloud';
  } catch (err) {
    console.warn('Firestore unavailable, using local chat storage:', (err as Error)?.message || err);
    return 'local';
  }
}

/* --------------------------------------------------------- subscriptions */

const mapSessionDoc = (snapshotDoc: any): StoredSession => {
  const data = snapshotDoc.data() || {};
  return {
    id: snapshotDoc.id,
    title: data.title || 'New Chat',
    isPinned: !!data.isPinned,
    userId: data.userId,
    createdAt: (data.createdAt as Timestamp)?.toDate?.() ?? null,
    lastUpdatedAt: (data.lastUpdatedAt as Timestamp)?.toDate?.() ?? null,
  };
};

const mapMessageDoc = (snapshotDoc: any): StoredMessage => {
  const data = snapshotDoc.data() || {};
  return {
    id: snapshotDoc.id,
    role: data.role === 'user' ? 'user' : 'bot',
    content: data.content || '',
    image: data.image || null,
    timestamp: (data.timestamp as Timestamp)?.toDate?.() ?? null,
  };
};

export function subscribeSessions(
  mode: StorageMode,
  uid: string | null,
  onRows: (rows: StoredSession[]) => void,
  onCloudError?: (error: unknown) => void,
): () => void {
  if (mode === 'cloud' && uid) {
    const q = query(collection(db, 'users', uid, 'sessions'), orderBy('lastUpdatedAt', 'desc'));
    return onSnapshot(
      q,
      (snapshot) => onRows(snapshot.docs.map(mapSessionDoc)),
      (error) => {
        console.warn('Cloud sessions could not be loaded:', error?.message || error);
        onCloudError?.(error);
        onRows(readLocalSessions());
      },
    );
  }

  const listener = (rows: StoredSession[]) => onRows(rows);
  sessionListeners.add(listener);
  onRows(readLocalSessions());
  return () => {
    sessionListeners.delete(listener);
  };
}

export function subscribeMessages(
  mode: StorageMode,
  uid: string | null,
  sessionId: string,
  onRows: (rows: StoredMessage[]) => void,
  onCloudError?: (error: unknown) => void,
): () => void {
  if (mode === 'cloud' && uid) {
    const q = query(
      collection(db, 'users', uid, 'sessions', sessionId, 'messages'),
      orderBy('timestamp', 'asc'),
    );
    return onSnapshot(
      q,
      (snapshot) => onRows(snapshot.docs.map(mapMessageDoc)),
      (error) => {
        console.warn('Cloud messages could not be loaded:', error?.message || error);
        onCloudError?.(error);
        onRows(readLocalMessages(sessionId));
      },
    );
  }

  const listener = (rows: StoredMessage[]) => onRows(rows);
  const bucket = messageListeners.get(sessionId) ?? new Set();
  bucket.add(listener);
  messageListeners.set(sessionId, bucket);
  onRows(readLocalMessages(sessionId));

  return () => {
    const current = messageListeners.get(sessionId);
    if (!current) return;
    current.delete(listener);
    if (current.size === 0) messageListeners.delete(sessionId);
  };
}

/* --------------------------------------------------------------- writes */

export async function createSession(
  mode: StorageMode,
  uid: string | null,
  session: { id: string; title: string },
): Promise<void> {
  if (mode === 'cloud' && uid) {
    await setDoc(doc(db, 'users', uid, 'sessions', session.id), {
      id: session.id,
      userId: uid,
      title: session.title,
      createdAt: serverTimestamp(),
      lastUpdatedAt: serverTimestamp(),
    });
    return;
  }

  const now = new Date().toISOString();
  const rows = readLocalSessions().filter((row) => row.id !== session.id);
  rows.push({
    id: session.id,
    title: session.title,
    isPinned: false,
    createdAt: now as unknown as Date,
    lastUpdatedAt: now as unknown as Date,
  });
  writeJSON(SESSIONS_KEY, rows);
  emitSessions();
}

export async function updateSession(
  mode: StorageMode,
  uid: string | null,
  sessionId: string,
  patch: { title?: string; isPinned?: boolean },
): Promise<void> {
  if (mode === 'cloud' && uid) {
    await updateDoc(doc(db, 'users', uid, 'sessions', sessionId), {
      ...patch,
      lastUpdatedAt: serverTimestamp(),
    });
    return;
  }

  const rows = readLocalSessions().map((row) =>
    row.id === sessionId
      ? { ...row, ...patch, lastUpdatedAt: new Date().toISOString() as unknown as Date }
      : row,
  );
  writeJSON(SESSIONS_KEY, rows);
  emitSessions();
}

export async function deleteSession(
  mode: StorageMode,
  uid: string | null,
  sessionId: string,
): Promise<void> {
  if (mode === 'cloud' && uid) {
    await deleteDoc(doc(db, 'users', uid, 'sessions', sessionId));
    return;
  }

  writeJSON(
    SESSIONS_KEY,
    readLocalSessions().filter((row) => row.id !== sessionId),
  );
  writeJSON(messagesKey(sessionId), []);
  emitSessions();
}

export async function saveMessage(
  mode: StorageMode,
  uid: string | null,
  sessionId: string,
  message: { id: string; role: 'user' | 'bot'; content: string; image?: string | null },
): Promise<void> {
  if (mode === 'cloud' && uid) {
    await setDoc(doc(db, 'users', uid, 'sessions', sessionId, 'messages', message.id), {
      id: message.id,
      role: message.role,
      content: message.content,
      ...(message.image ? { image: message.image } : {}),
      timestamp: serverTimestamp(),
    });
    await updateDoc(doc(db, 'users', uid, 'sessions', sessionId), {
      lastUpdatedAt: serverTimestamp(),
    });
    return;
  }

  const rows = readLocalMessages(sessionId).filter((row) => row.id !== message.id);
  rows.push({
    id: message.id,
    role: message.role,
    content: message.content,
    image: message.image || null,
    timestamp: new Date().toISOString() as unknown as Date,
  });
  writeJSON(messagesKey(sessionId), rows);

  const sessions = readLocalSessions().map((row) =>
    row.id === sessionId
      ? { ...row, lastUpdatedAt: new Date().toISOString() as unknown as Date }
      : row,
  );
  writeJSON(SESSIONS_KEY, sessions);

  emitMessages(sessionId);
  emitSessions();
}

export async function deleteMessage(
  mode: StorageMode,
  uid: string | null,
  sessionId: string,
  messageId: string,
): Promise<void> {
  if (mode === 'cloud' && uid) {
    await deleteDoc(doc(db, 'users', uid, 'sessions', sessionId, 'messages', messageId));
    return;
  }

  writeJSON(
    messagesKey(sessionId),
    readLocalMessages(sessionId).filter((row) => row.id !== messageId),
  );
  emitMessages(sessionId);
}

export async function clearMessages(
  mode: StorageMode,
  uid: string | null,
  sessionId: string,
): Promise<void> {
  if (mode === 'cloud' && uid) {
    const { getDocs } = await import('firebase/firestore');
    const snapshot = await getDocs(collection(db, 'users', uid, 'sessions', sessionId, 'messages'));
    await Promise.all(snapshot.docs.map((entry) => deleteDoc(entry.ref)));
    return;
  }

  writeJSON(messagesKey(sessionId), []);
  emitMessages(sessionId);
}

/** Copy an in-memory chat into the local store before switching backends. */
export function seedLocalStore(sessions: StoredSession[], sessionId: string | null, messages: StoredMessage[]): void {
  const known = readLocalSessions();
  const byId = new Map(known.map((row) => [row.id, row]));
  sessions.forEach((row) => {
    if (!byId.has(row.id)) byId.set(row.id, row);
  });
  writeJSON(SESSIONS_KEY, Array.from(byId.values()));
  if (sessionId && messages.length > 0) {
    const existing = new Map(readLocalMessages(sessionId).map((row) => [row.id, row]));
    messages.forEach((row) => existing.set(row.id, row));
    writeJSON(messagesKey(sessionId), Array.from(existing.values()));
  }
  emitSessions();
  if (sessionId) emitMessages(sessionId);
}
