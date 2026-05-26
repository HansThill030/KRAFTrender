"use client";

import { ChangeEvent, DragEvent, useEffect, useRef, useState } from "react";

type UploadedImage = {
  file: File;
  previewUrl: string;
};

function UploadIcon() {
  return (
    <svg
      aria-hidden="true"
      className="h-10 w-10 text-zinc-300"
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
      strokeWidth="1.5"
    >
      <path
        strokeLinecap="round"
        strokeLinejoin="round"
        d="M12 16.5V4.75m0 0 4.25 4.25M12 4.75 7.75 9M4.75 16.25v1.5a1.5 1.5 0 0 0 1.5 1.5h11.5a1.5 1.5 0 0 0 1.5-1.5v-1.5"
      />
    </svg>
  );
}

function UploadDropzone({
  image,
  onImageSelect,
  onRender,
}: {
  image: UploadedImage | null;
  onImageSelect: (file: File) => void;
  onRender: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);

    const file = event.dataTransfer.files?.[0];
    if (file?.type.startsWith("image/")) {
      onImageSelect(file);
    }
  }

  function handleInputChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file?.type.startsWith("image/")) {
      onImageSelect(file);
    }
  }

  return (
    <section className="mx-auto flex w-full max-w-4xl flex-col items-center">
      <div
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            inputRef.current?.click();
          }
        }}
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={[
          "group relative flex min-h-[420px] w-full cursor-pointer flex-col items-center justify-center overflow-hidden rounded-2xl border border-dashed p-8 text-center transition duration-300",
          "bg-zinc-950/70 shadow-2xl shadow-black/30 backdrop-blur",
          isDragging
            ? "border-white bg-zinc-900/90"
            : "border-zinc-700 hover:border-zinc-400 hover:bg-zinc-900/80",
        ].join(" ")}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="sr-only"
          onChange={handleInputChange}
        />

        {image ? (
          <div className="grid w-full gap-6 lg:grid-cols-[1.15fr_0.85fr] lg:items-center">
            <div className="overflow-hidden rounded-xl border border-zinc-800 bg-black">
              <img
                src={image.previewUrl}
                alt="Preview do print original do SketchUp"
                className="h-[320px] w-full object-cover"
              />
            </div>

            <div className="flex flex-col items-start text-left">
              <span className="mb-3 rounded-full border border-zinc-700 px-3 py-1 text-xs uppercase tracking-[0.2em] text-zinc-400">
                Arquivo pronto
              </span>
              <h2 className="text-2xl font-semibold text-white">
                {image.file.name}
              </h2>
              <p className="mt-3 text-sm leading-6 text-zinc-400">
                O print foi carregado. Agora envie para a IA transformar a cena
                em um render arquitetonico ultrarrealista.
              </p>
              <button
                type="button"
                onClick={(event) => {
                  event.stopPropagation();
                  onRender();
                }}
                className="mt-7 rounded-xl bg-white px-6 py-3 text-sm font-semibold text-zinc-950 shadow-lg shadow-white/10 transition hover:bg-zinc-200 focus:outline-none focus:ring-2 focus:ring-white focus:ring-offset-2 focus:ring-offset-zinc-950"
              >
                Renderizar Ambiente
              </button>
            </div>
          </div>
        ) : (
          <>
            <div className="mb-7 rounded-2xl border border-zinc-800 bg-zinc-900 p-5 shadow-inner shadow-white/5 transition group-hover:border-zinc-600">
              <UploadIcon />
            </div>
            <h2 className="text-3xl font-semibold text-white">
              Arraste o print do SketchUp
            </h2>
            <p className="mt-4 max-w-md text-sm leading-6 text-zinc-400">
              Solte uma imagem aqui ou clique para selecionar um arquivo. Use
              JPG, PNG ou WEBP para preparar o render.
            </p>
          </>
        )}
      </div>
    </section>
  );
}

function ProcessingView() {
  return (
    <section className="mx-auto w-full max-w-4xl overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950/80 p-8 shadow-2xl shadow-black/30">
      <div className="flex items-center justify-between gap-6">
        <div>
          <span className="text-xs uppercase tracking-[0.28em] text-zinc-500">
            Processando na nuvem
          </span>
          <h2 className="mt-3 text-3xl font-semibold text-white">
            A IA esta refinando luz, materiais e atmosfera
          </h2>
        </div>
        <div className="hidden h-14 w-14 animate-pulse rounded-full border border-zinc-700 bg-zinc-900 shadow-inner shadow-white/5 sm:block" />
      </div>

      <div className="mt-10 grid gap-4 md:grid-cols-3">
        <div className="h-48 animate-pulse rounded-xl bg-zinc-900" />
        <div className="h-48 animate-pulse rounded-xl bg-zinc-900 [animation-delay:150ms]" />
        <div className="h-48 animate-pulse rounded-xl bg-zinc-900 [animation-delay:300ms]" />
      </div>

      <div className="mt-8 h-2 overflow-hidden rounded-full bg-zinc-900">
        <div className="h-full w-2/3 animate-pulse rounded-full bg-white" />
      </div>
    </section>
  );
}

function ResultView({
  image,
  resultImage,
  onReset,
}: {
  image: UploadedImage;
  resultImage: string;
  onReset: () => void;
}) {
  return (
    <section className="mx-auto w-full max-w-6xl">
      <div className="grid gap-5 lg:grid-cols-2">
        <ImagePanel
          label="Antes"
          title="Print original"
          imageUrl={image.previewUrl}
          alt="Print original do SketchUp"
        />
        <ImagePanel
          label="Depois"
          title="Render finalizado"
          imageUrl={resultImage}
          alt="Render finalizado por IA"
          featured
        />
      </div>

      <div className="mt-8 flex flex-col items-center justify-center gap-3 sm:flex-row">
        <a
          href={resultImage}
          download="render-finalizado.png"
          className="rounded-xl bg-white px-7 py-3 text-sm font-semibold text-zinc-950 shadow-lg shadow-white/10 transition hover:bg-zinc-200 focus:outline-none focus:ring-2 focus:ring-white focus:ring-offset-2 focus:ring-offset-zinc-950"
        >
          Baixar Render
        </a>
        <button
          type="button"
          onClick={onReset}
          className="rounded-xl border border-zinc-700 px-7 py-3 text-sm font-semibold text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-900"
        >
          Novo ambiente
        </button>
      </div>
    </section>
  );
}

function ImagePanel({
  label,
  title,
  imageUrl,
  alt,
  featured = false,
}: {
  label: string;
  title: string;
  imageUrl: string;
  alt: string;
  featured?: boolean;
}) {
  return (
    <article
      className={[
        "overflow-hidden rounded-2xl border bg-zinc-950 shadow-2xl shadow-black/25",
        featured ? "border-zinc-500" : "border-zinc-800",
      ].join(" ")}
    >
      <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
        <div>
          <span className="text-xs uppercase tracking-[0.24em] text-zinc-500">
            {label}
          </span>
          <h3 className="mt-1 text-lg font-semibold text-white">{title}</h3>
        </div>
      </div>
      <img src={imageUrl} alt={alt} className="h-[420px] w-full object-cover" />
    </article>
  );
}

export default function Home() {
  const [image, setImage] = useState<UploadedImage | null>(null);
  const [loading, setLoading] = useState(false);
  const [resultImage, setResultImage] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (image?.previewUrl) {
        URL.revokeObjectURL(image.previewUrl);
      }
    };
  }, [image]);

  function handleImageSelect(file: File) {
    if (image?.previewUrl) {
      URL.revokeObjectURL(image.previewUrl);
    }

    setResultImage(null);
    setImage({
      file,
      previewUrl: URL.createObjectURL(file),
    });
  }

  async function handleRender() {
    if (!image) return;

    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("image", image.file);

      /*
        Troque o mock abaixo pela chamada real quando a rota estiver pronta:

        const response = await fetch("/api/render", {
          method: "POST",
          body: formData,
        });

        const data = await response.json();
        setResultImage(data.renderUrl);
      */
      await new Promise((resolve) => setTimeout(resolve, 2400));
      setResultImage(image.previewUrl);
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    if (image?.previewUrl) {
      URL.revokeObjectURL(image.previewUrl);
    }

    setImage(null);
    setLoading(false);
    setResultImage(null);
  }

  return (
    <main className="min-h-screen bg-zinc-950 px-5 py-8 text-zinc-100 sm:px-8 lg:px-10">
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(circle_at_top,rgba(255,255,255,0.08),transparent_34rem)]" />

      <div className="relative mx-auto flex min-h-[calc(100vh-4rem)] max-w-7xl flex-col">
        <header className="flex items-center justify-between border-b border-white/10 pb-6">
          <div>
            <p className="text-xs uppercase tracking-[0.3em] text-zinc-500">
              AI Architecture Studio
            </p>
            <h1 className="mt-3 text-3xl font-semibold tracking-tight text-white sm:text-5xl">
              Render ultrarrealista a partir do SketchUp
            </h1>
          </div>
        </header>

        <div className="flex flex-1 items-center py-10">
          {loading ? (
            <ProcessingView />
          ) : resultImage && image ? (
            <ResultView
              image={image}
              resultImage={resultImage}
              onReset={handleReset}
            />
          ) : (
            <UploadDropzone
              image={image}
              onImageSelect={handleImageSelect}
              onRender={handleRender}
            />
          )}
        </div>
      </div>
    </main>
  );
}
