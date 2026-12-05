import type { PipelineOptions, QualityPreset, RoleId, ToolId, WizToolId } from "./api";

export interface ToolMeta {
  id: ToolId;
  n: string;
  navLabel: string;
  d: string;
  out: string;
  min: string;
  who: string;
  kind: "wiz" | "page";
}

export const TOOLS: Record<ToolId, ToolMeta> = {
  sub: {
    id: "sub",
    n: "Subtitle a video",
    navLabel: "Subtitles",
    d: "Create timed subtitles in English, Hindi or Marathi.",
    out: "SRT and WebVTT subtitle files",
    min: "Fast · audio & speech only",
    who: "Subtitling, Localisation",
    kind: "wiz",
  },
  dub: {
    id: "dub",
    n: "Dub into another language",
    navLabel: "Dubbing",
    d: "Add a Hindi or Marathi voice-over and keep the original music.",
    out: "A video with an extra audio track",
    min: "Balanced · voice & mixing",
    who: "Localisation",
    kind: "wiz",
  },
  reel: {
    id: "reel",
    n: "Make a highlight reel",
    navLabel: "Highlight reel",
    d: "Cut the best moments into a short clip, including a vertical version.",
    out: "16:9 and 9:16 clips",
    min: "Fast · shots & framing",
    who: "Social media",
    kind: "wiz",
  },
  tags: {
    id: "tags",
    n: "Add chapters and tags",
    navLabel: "Chapters and tags",
    d: "Get chapters, a short synopsis and labels for your catalogue.",
    out: "Chapter list, synopsis, tags",
    min: "Fast · Gemini VLM + search index",
    who: "Archive, Editorial",
    kind: "wiz",
  },
  find: {
    id: "find",
    n: "Find a moment",
    navLabel: "Find a moment",
    d: "Describe a scene in your own words and jump to it.",
    out: "Matching clips with timestamps",
    min: "Instant",
    who: "Everyone",
    kind: "page",
  },
  check: {
    id: "check",
    n: "Check for a re-upload",
    navLabel: "Re-upload check",
    d: "Upload a short audio clip to see if it already exists.",
    out: "Match, or no match",
    min: "Instant",
    who: "Archive and compliance",
    kind: "page",
  },
};

export const TOOL_ORDER: ToolId[] = ["sub", "dub", "reel", "tags", "find", "check"];

export interface RoleMeta {
  id: RoleId;
  n: string;
  u: string;
  t: ToolId[];
  l: string;
}

export const ROLES: Record<RoleId, RoleMeta> = {
  sub: {
    id: "sub",
    n: "Subtitling team",
    u: "Priya",
    t: ["sub", "tags"],
    l: "Subtitles that need a human check appear in your Review queue.",
  },
  loc: {
    id: "loc",
    n: "Localisation team",
    u: "Arjun",
    t: ["dub", "sub"],
    l: "Manage multilingual Hindi and Marathi voice-overs and cue timing.",
  },
  soc: {
    id: "soc",
    n: "Social media team",
    u: "Meera",
    t: ["reel", "find"],
    l: "Pick a video and cut the best moments into 16:9 and 9:16 reels.",
  },
  arc: {
    id: "arc",
    n: "Archive and compliance",
    u: "Rohan",
    t: ["check", "find", "tags"],
    l: "Check new uploads against your catalogue and manage tags.",
  },
};

export interface WizardOptionSpec {
  k: string;
  l: string;
  h: string;
  t: "multi" | "one" | "tog";
  c?: string[];
  v: string[] | string | boolean;
}

const SPEED_CHOICE: WizardOptionSpec = {
  k: "speed",
  l: "Processing speed",
  h: "Fast mode uses lightweight Whisper & histogram shot detection (~3x faster).",
  t: "one",
  c: ["Fast", "Balanced", "Best"],
  v: "Fast",
};

export const WIZARD_OPTS: Record<WizToolId, WizardOptionSpec[]> = {
  sub: [
    {
      k: "lang",
      l: "Which languages?",
      h: "Pick one or more. Each language gets its own file.",
      t: "multi",
      c: ["English", "Hindi", "Marathi"],
      v: ["English", "Hindi"],
    },
    {
      k: "fmt",
      l: "Which file type?",
      h: "SRT works almost everywhere. WebVTT is for web players.",
      t: "one",
      c: ["SRT", "WebVTT", "Both"],
      v: "Both",
    },
    SPEED_CHOICE,
    {
      k: "burn",
      l: "Burn subtitles into the picture",
      h: "For social posts where viewers can’t turn captions on.",
      t: "tog",
      v: false,
    },
    {
      k: "rv",
      l: "Ask a person to check before publishing",
      h: "Recommended. Lines that look risky go to the Review queue.",
      t: "tog",
      v: true,
    },
  ],
  dub: [
    {
      k: "lang",
      l: "Dub into which language?",
      h: "The original audio is kept as another track.",
      t: "one",
      c: ["Hindi", "Marathi"],
      v: "Hindi",
    },
    {
      k: "voice",
      l: "Which voice?",
      h: "Select the neural voice used for synthesis.",
      t: "one",
      c: ["Female", "Male"],
      v: "Female",
    },
    SPEED_CHOICE,
    {
      k: "bg",
      l: "Keep the original music and effects",
      h: "Separates stems and lowers music whenever the voice speaks.",
      t: "tog",
      v: true,
    },
    {
      k: "rv",
      l: "Ask a person to approve the dub",
      h: "Recommended. Fast lines are flagged for a quick check.",
      t: "tog",
      v: true,
    },
  ],
  reel: [
    {
      k: "len",
      l: "How long should the reel be?",
      h: "The best shots are picked until this length is reached.",
      t: "one",
      c: ["30 sec", "45 sec", "60 sec"],
      v: "45 sec",
    },
    {
      k: "fmt",
      l: "Which shapes?",
      h: "Vertical is for phones and short-video apps.",
      t: "multi",
      c: ["16:9 landscape", "9:16 vertical"],
      v: ["16:9 landscape", "9:16 vertical"],
    },
    SPEED_CHOICE,
    {
      k: "fol",
      l: "Keep the main subject in the vertical crop",
      h: "Runs person tracking so the 9:16 crop follows the action.",
      t: "tog",
      v: true,
    },
    {
      k: "cap",
      l: "Add captions",
      h: "Runs speech recognition to pair subtitles with the highlight reel.",
      t: "tog",
      v: false,
    },
  ],
  tags: [
    SPEED_CHOICE,
    {
      k: "ch",
      l: "Chapters",
      h: "A timestamped list, like a book’s contents.",
      t: "tog",
      v: true,
    },
    {
      k: "sy",
      l: "Short synopsis",
      h: "Concise summary in English and Hindi.",
      t: "tog",
      v: true,
    },
    {
      k: "tg",
      l: "Catalogue tags",
      h: "Genre, mood and content advisory from our approved list.",
      t: "tog",
      v: true,
    },
    {
      k: "rv",
      l: "Ask a person to check the tags",
      h: "Advisory or uncertain tags go to the Review queue.",
      t: "tog",
      v: true,
    },
  ],
};

const LANG_TO_ISO: Record<string, string> = {
  English: "en",
  Hindi: "hi",
  Marathi: "mr",
};

export function wizardStateToOptions(
  tool: WizToolId,
  values: Record<string, unknown>
): PipelineOptions {
  const speedRaw = String(values.speed || "Fast").toLowerCase();
  const preset: QualityPreset =
    speedRaw === "best" ? "best" : speedRaw === "balanced" ? "balanced" : "fast";

  if (tool === "sub") {
    const chosenLangs = (Array.isArray(values.lang) ? values.lang : ["English", "Hindi"])
      .map((l) => LANG_TO_ISO[String(l)] || "en")
      .filter(Boolean);
    const fmtRaw = String(values.fmt || "Both").toLowerCase();
    const fmt = fmtRaw === "srt" ? "srt" : fmtRaw === "webvtt" ? "vtt" : "both";
    return {
      tool: "sub",
      run_shots: false,
      run_vision: false,
      run_audio_ai: false,
      run_audio_separation: false,
      run_speech: true,
      run_dubbing: false,
      subtitle_langs: chosenLangs.length ? chosenLangs : ["en"],
      dub_target_langs: [],
      run_vlm: false,
      run_search_index: false,
      run_highlights: false,
      run_transcode: false,
      quality_preset: preset,
      subtitle_format: fmt,
      burn_subtitles: Boolean(values.burn),
      require_review: Boolean(values.rv ?? true),
    };
  }

  if (tool === "dub") {
    const langIso = LANG_TO_ISO[String(values.lang || "Hindi")] || "hi";
    const keepBg = Boolean(values.bg ?? true);
    const voice = String(values.voice || "Female").toLowerCase() === "male" ? "male" : "female";
    return {
      tool: "dub",
      run_shots: false,
      run_vision: false,
      run_audio_ai: keepBg,
      run_audio_separation: keepBg,
      run_speech: true,
      run_dubbing: true,
      subtitle_langs: ["en", langIso].filter((v, i, a) => a.indexOf(v) === i),
      dub_target_langs: [langIso],
      run_vlm: false,
      run_search_index: false,
      run_highlights: false,
      run_transcode: false,
      quality_preset: preset,
      voice_gender: voice,
      require_review: Boolean(values.rv ?? true),
    };
  }

  if (tool === "reel") {
    const secNum = Number.parseFloat(String(values.len || "45 sec").split(" ")[0]) || 45;
    const shapes = Array.isArray(values.fmt)
      ? values.fmt.map(String)
      : ["16:9 landscape", "9:16 vertical"];
    const makeVert = shapes.some((s) => s.includes("9:16"));
    const makeLand = shapes.some((s) => s.includes("16:9")) || !makeVert;
    const followSubject = Boolean(values.fol ?? true);
    const addCaptions = Boolean(values.cap);
    return {
      tool: "reel",
      run_shots: true,
      run_vision: followSubject,
      run_audio_ai: true,
      run_audio_separation: false,
      run_speech: addCaptions,
      run_dubbing: false,
      subtitle_langs: addCaptions ? ["en"] : [],
      dub_target_langs: [],
      run_vlm: false,
      run_search_index: false,
      run_highlights: true,
      run_transcode: false,
      quality_preset: preset,
      target_reel_duration_s: secNum,
      make_vertical: makeVert,
      make_landscape: makeLand,
      require_review: false,
    };
  }

  // tags
  return {
    tool: "tags",
    run_shots: true,
    run_vision: false,
    run_audio_ai: true,
    run_audio_separation: false,
    run_speech: true,
    run_dubbing: false,
    subtitle_langs: ["en"],
    dub_target_langs: [],
    run_vlm: true,
    run_search_index: true,
    run_highlights: false,
    run_transcode: false,
    quality_preset: preset,
    include_chapters: Boolean(values.ch ?? true),
    include_synopsis: Boolean(values.sy ?? true),
    include_tags: Boolean(values.tg ?? true),
    require_review: Boolean(values.rv ?? true),
  };
}

export const GUIDE_SITUATIONS: Array<[string, ToolId]> = [
  ["I have a finished video with no subtitles", "sub"],
  ["I need the video in Hindi or Marathi, spoken", "dub"],
  ["I have a long video and need a short clip for social", "reel"],
  ["I need chapters or labels for the catalogue", "tags"],
  ["I remember a scene but not which video", "find"],
  ["Someone sent me a clip. Do we already have it?", "check"],
];

export const GLOSSARY: Array<[string, string]> = [
  ["Shot", "One continuous piece of video between two cuts. We split a video into shots to find scenes."],
  ["Subtitle cue", "One piece of subtitle text shown for a few seconds. Cues have limits so people can read them."],
  ["Reading speed", "How many characters appear per second. Above 17 is hard to read."],
  ["Diarisation", "Working out who is speaking. Used to label speakers in the transcript."],
  ["Loudness (LUFS)", "How loud a video sounds overall. Broadcast uses -23 LUFS so all content plays at a similar level."],
  ["Fingerprint", "A compact signature of a clip’s audio, used to spot re-uploads even after compression."],
];

export function fmtClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

export function fmtDurationLabel(sec?: number | null): string {
  if (!sec || sec <= 0) return "—";
  return fmtClock(sec);
}

export function countCueMetrics(txt: string, dur: number) {
  const lines = (txt || " ").split("\n");
  const maxChars = Math.max(...lines.map((l) => l.length), 0);
  const safeDur = Math.max(0.1, dur);
  const cps = txt.replace(/\n/g, "").length / safeDur;
  return {
    mx: maxChars,
    n: lines.length,
    cps,
    ok: [maxChars <= 42, lines.length <= 2, cps <= 17] as [boolean, boolean, boolean],
  };
}

export const STAGE_LABELS: Record<string, { title: string; desc: string }> = {
  ingest: {
    title: "Preparing the video",
    desc: "Probing streams, making a fast working copy, and normalising audio loudness.",
  },
  shots: {
    title: "Finding the scenes",
    desc: "Detecting cuts between shots and extracting keyframe thumbnails.",
  },
  vision: {
    title: "Locating subjects",
    desc: "Tracking people and motion across frames for 9:16 smart framing.",
  },
  audio_ai: {
    title: "Analysing audio",
    desc: "Classifying sound events, enhancing dialogue, and computing audio fingerprints.",
  },
  speech: {
    title: "Listening and drafting text",
    desc: "Transcribing speech, detecting speakers, writing SRT/VTT files, and voicing dubs.",
  },
  vlm: {
    title: "Understanding scenes & tags",
    desc: "Generating shot descriptions, chapters, synopsis, and approved catalogue tags.",
  },
  search: {
    title: "Indexing for search",
    desc: "Embedding visual, audio, and text moments into the searchable library.",
  },
  highlights: {
    title: "Scoring & building the reel",
    desc: "Scoring moments and exporting landscape 16:9 and vertical 9:16 highlight clips.",
  },
  transcode: {
    title: "Adaptive bitrate packaging",
    desc: "Rendering HLS renditions and master playlist.",
  },
};
