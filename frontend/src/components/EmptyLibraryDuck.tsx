import React from "react";

/** A small, quiet illustration for the reader before a person chooses a note. */
export const EmptyLibraryDuck: React.FC = () => (
  <svg className="empty-duck" viewBox="0 0 180 130" role="img" aria-label="A duck waiting beside a note">
    <path d="M20 108h140" className="duck-line duck-water" />
    <path d="M38 113c10 5 20 5 30 0s20-5 30 0 20 5 30 0 20-5 30 0" className="duck-line duck-water" />
    <path d="M83 82c-5-19 3-34 20-34 13 0 24 8 24 25 0 15-13 25-31 25-12 0-21-5-25-16Z" className="duck-fill" />
    <circle cx="108" cy="42" r="15" className="duck-fill" />
    <circle cx="113" cy="39" r="2.2" className="duck-eye" />
    <path d="M121 45h17l-8 7Z" className="duck-beak" />
    <path d="M89 77c8-8 19-7 26 1" className="duck-line" />
    <path d="M55 89V45c0-4 3-7 7-7h21c4 0 7 3 7 7v44Z" className="duck-note" />
    <path d="M64 54h17M64 63h17M64 72h11" className="duck-line duck-note-lines" />
  </svg>
);
