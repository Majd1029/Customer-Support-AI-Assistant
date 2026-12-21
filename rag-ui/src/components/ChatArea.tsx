import { useEffect, useRef } from 'react';
import type { Message } from '../types';
import MessageComponent from './Message';
import TypingIndicator from './TypingIndicator';

interface ChatAreaProps {
  messages:       Message[];
  isStreaming:    boolean;
  onExampleClick: (q: string) => void;
  username?:      string;
  onFeedback?:    (messageId: string, rating: 1 | -1) => void;
}

export default function ChatArea({ messages, isStreaming, onExampleClick, username, onFeedback }: ChatAreaProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="flex-1 overflow-y-auto">
        <EmptyState onExampleClick={onExampleClick} />
        <div ref={bottomRef} />
      </div>
    );
  }

  // Show typing indicator only when streaming and the last assistant message is still empty
  const lastMsg = messages[messages.length - 1];
  const showTyping =
    isStreaming &&
    lastMsg.role === 'assistant' &&
    lastMsg.streaming &&
    lastMsg.content === '' &&
    !lastMsg.error;

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6 md:px-8">
      <div className="max-w-3xl mx-auto space-y-6">
        {messages.map(msg => (
          <MessageComponent
            key={msg.id}
            message={msg}
            username={username}
            onFeedback={
              msg.role === 'assistant' && onFeedback
                ? (rating: 1 | -1) => onFeedback(msg.id, rating)
                : undefined
            }
          />
        ))}
        {showTyping && (
          <div className="flex gap-2.5">
            {/* Spacer to align with assistant avatar */}
            <div className="w-7 flex-shrink-0" />
            <TypingIndicator />
          </div>
        )}
      </div>
      <div ref={bottomRef} />
    </div>
  );
}

// ── Empty state ───────────────────────────────────────────────────────────────
function EmptyState(_props: { onExampleClick: (q: string) => void }) {
  return (
    <div
      className="flex flex-col items-center justify-center min-h-full px-6 py-16 text-center"
      style={{ minHeight: 'calc(100vh - 180px)' }}
    >
      <img src="/logo.png" alt="Sun & Sun" width={120} height={120} />

      <h2
        className="mt-6 text-xl font-semibold"
        style={{ color: 'var(--text-primary)' }}
      >
        Ask anything about your documents
      </h2>
    </div>
  );
}
