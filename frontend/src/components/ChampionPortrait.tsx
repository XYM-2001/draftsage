import { memo, useState } from "react";

interface ChampionPortraitProps {
  name: string;
  iconUrl?: string;
  size?: "sm" | "md" | "lg";
}

export const ChampionPortrait = memo(function ChampionPortrait({
  name,
  iconUrl,
  size = "md",
}: ChampionPortraitProps) {
  const [failedUrl, setFailedUrl] = useState("");
  const imgFailed = Boolean(iconUrl && failedUrl === iconUrl);
  const initials = name
    ? name
        .split(/[\s']+/)
        .map((w) => w[0])
        .join("")
        .slice(0, 2)
        .toUpperCase()
    : "?";

  const cls =
    size === "lg"
      ? "champ-avatar champ-avatar--lg"
      : size === "sm"
      ? "pool-chip-avatar"
      : "champ-avatar";

  return (
    <div className={cls} title={name || "Unselected"}>
      {iconUrl && !imgFailed ? (
        <img
          src={iconUrl}
          alt={name}
          loading="lazy"
          decoding="async"
          onError={() => setFailedUrl(iconUrl)}
        />
      ) : (
        <span>{initials}</span>
      )}
    </div>
  );
});
