def run(counts, params):
    area = counts["total_px"] if counts["full_top"] else counts["mask_px"]
    return {"covered": area, "ratio": area / max(1, counts["total_px"])}
