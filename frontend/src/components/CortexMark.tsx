import React from "react";

interface CortexMarkProps {
  size?: number;
  title?: string;
}

/** A compact vector octopus mark for Cortex. */
export const CortexMark: React.FC<CortexMarkProps> = ({ size = 28, title = "Cortex" }) => (
  <svg width={size} height={size} viewBox="0 0 48 48" fill="none" role="img" aria-label={title}>
    <path
      d="M13.2 22.5c0-8.1 4.7-13.2 10.8-13.2s10.8 5.1 10.8 13.2c0 3.9-1.1 6.9-2.8 9.3"
      stroke="currentColor" strokeWidth="3.2" strokeLinecap="round"
    />
    <path
      d="M16.7 28.2c-3.6 1.6-5.2 4.8-4 7.3 1.1 2.3 3.7 2.1 5.2-.2 1.4-2.2.3-5.3-1.2-7.1Zm6.5 1.2c-2.5 2.8-2.9 6.2-.8 7.8 2 1.5 4.1-.2 4-2.9-.1-2.4-1.9-4.3-3.2-4.9Zm7.1-1.2c1.5 1.8 2.6 4.9 1.2 7.1-1.5 2.3-4.1 2.5-5.2.2-1.2-2.5.4-5.7 4-7.3Zm-16.1-1.6c-1.9-.5-4.6.3-5.2 2.7-.7 2.7 1.5 4.1 3.7 3.1 2.2-1 2.7-4.1 1.5-5.8Zm19.6 0c1.9-.5 4.6.3 5.2 2.7.7 2.7-1.5 4.1-3.7 3.1-2.2-1-2.7-4.1-1.5-5.8Z"
      stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"
    />
    <circle cx="20" cy="21" r="1.7" fill="currentColor" />
    <circle cx="28" cy="21" r="1.7" fill="currentColor" />
  </svg>
);
