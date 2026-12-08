<figure class="ad-modes">
<svg viewBox="0 0 760 330" role="img" aria-label="Forward mode: one input, the metallicity, passes through the converged model to every output. Reverse mode: one output, SO2, is traced back through the converged model to every reaction rate.">
<defs>
<marker id="ad-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ad-accent-fill"/></marker>
</defs>
<text x="180" y="26" text-anchor="middle" class="ad-title">Forward mode (jvp)</text>
<text x="180" y="46" text-anchor="middle" class="ad-sub">one input → every output, in one pass</text>
<text x="570" y="26" text-anchor="middle" class="ad-title">Reverse mode (vjp)</text>
<text x="570" y="46" text-anchor="middle" class="ad-sub">one output → every input, in one solve</text>
<line x1="380" y1="20" x2="380" y2="310" class="ad-rule"/>
<circle cx="40" cy="170" r="22" class="ad-node ad-hot"/>
<text x="40" y="175" text-anchor="middle" class="ad-label">ln Z</text>
<text x="40" y="214" text-anchor="middle" class="ad-sub">metallicity</text>
<line x1="64" y1="170" x2="118" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<rect x="122" y="130" width="116" height="80" rx="8" class="ad-box"/>
<text x="180" y="166" text-anchor="middle" class="ad-label">converged</text>
<text x="180" y="186" text-anchor="middle" class="ad-label">model</text>
<line x1="240" y1="170" x2="284" y2="84" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="127" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="213" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="256" class="ad-flow" marker-end="url(#ad-arrow)"/>
<circle cx="300" cy="84" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="127" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="170" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="213" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="256" r="13" class="ad-node ad-hot"/>
<text x="320" y="88" class="ad-small">H₂O</text>
<text x="320" y="131" class="ad-small">CO₂</text>
<text x="320" y="174" class="ad-small">SO₂</text>
<text x="320" y="217" class="ad-small">…</text>
<text x="320" y="260" class="ad-small">spectrum</text>
<text x="180" y="300" text-anchor="middle" class="ad-sub">∂(every abundance, every wavelength) / ∂ ln Z</text>
<circle cx="440" cy="84" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="127" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="170" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="213" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="256" r="13" class="ad-node ad-hot"/>
<text x="418" y="88" text-anchor="end" class="ad-small">k₁</text>
<text x="418" y="131" text-anchor="end" class="ad-small">k₂</text>
<text x="418" y="174" text-anchor="end" class="ad-small">k₃</text>
<text x="418" y="217" text-anchor="end" class="ad-small">…</text>
<text x="418" y="260" text-anchor="end" class="ad-small">kₙ</text>
<line x1="510" y1="170" x2="456" y2="84" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="127" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="213" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="256" class="ad-flow" marker-end="url(#ad-arrow)"/>
<rect x="512" y="130" width="116" height="80" rx="8" class="ad-box"/>
<text x="570" y="166" text-anchor="middle" class="ad-label">converged</text>
<text x="570" y="186" text-anchor="middle" class="ad-label">model</text>
<line x1="684" y1="170" x2="632" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<circle cx="708" cy="170" r="22" class="ad-node ad-hot"/>
<text x="708" y="175" text-anchor="middle" class="ad-label">SO₂</text>
<text x="708" y="214" text-anchor="middle" class="ad-sub">one output</text>
<text x="570" y="300" text-anchor="middle" class="ad-sub">∂ SO₂ / ∂(every reaction rate)</text>
</svg>
</figure>
