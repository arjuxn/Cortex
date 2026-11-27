import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface MarkdownRendererProps {
  content: string;
  onCitationClick?: (citationId: number) => void;
}

function renderTextWithCitations(
  text: string,
  onCitationClick?: (id: number) => void,
): React.ReactNode {
  if (!onCitationClick) return text;
  const parts = text.split(/(\[\d+\])/g);
  if (parts.length === 1) return text;

  return parts.map((part, idx) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return <React.Fragment key={idx}>{part}</React.Fragment>;
    const citationId = Number(match[1]);
    return (
      <button
        key={idx}
        type="button"
        className="citation-pill"
        onClick={() => onCitationClick(citationId)}
        title={`Inspect Source [${citationId}]`}
      >
        {citationId}
      </button>
    );
  });
}

function transformChildren(
  children: React.ReactNode,
  onCitationClick?: (id: number) => void,
): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child === "string") {
      return renderTextWithCitations(child, onCitationClick);
    }
    return child;
  });
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({
  content,
  onCitationClick,
}) => {
  return (
    <div className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => <p>{transformChildren(children, onCitationClick)}</p>,
          li: ({ children }) => <li>{transformChildren(children, onCitationClick)}</li>,
          td: ({ children }) => <td>{transformChildren(children, onCitationClick)}</td>,
          blockquote: ({ children }) => (
            <blockquote>{transformChildren(children, onCitationClick)}</blockquote>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
};
