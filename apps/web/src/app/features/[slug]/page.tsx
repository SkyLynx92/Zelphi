import { notFound } from "next/navigation";

import { FeatureDetailPage } from "@/components/FeatureDetailPage";
import { LANDING_FEATURES, getLandingFeatureBySlug } from "@/lib/landingFeatures";

export function generateStaticParams() {
  return LANDING_FEATURES.map((feature) => ({
    slug: feature.slug,
  }));
}

export default async function FeatureRoutePage({
  params,
}: {
  params: Promise<{ slug: string }>;
}) {
  const { slug } = await params;
  const feature = getLandingFeatureBySlug(slug);
  if (!feature) {
    notFound();
  }
  return <FeatureDetailPage feature={feature} />;
}
