#!/usr/bin/env python3
"""Generate the standalone AgentRender README banner using only the standard library."""
from math import atan2, cos, hypot, pi, sin
from pathlib import Path
from random import Random

BANNER = Path(__file__).resolve().parents[1] / "assets/banner.svg"
WIDTH, HEIGHT = 1440, 480
CX, CY = 1095, 244
RADIUS = 43
STEPS = 240


def number(value):
    return f"{value:.1f}".removesuffix(".0")


def point(x, y):
    return f"{number(x)} {number(y)}"


def gradient(name, stops, axis='', radial=False):
    tag = "radialGradient" if radial else "linearGradient"
    body = ''.join(f'<stop offset="{offset}%" stop-color="#{color}"' +
                   (f' stop-opacity="{alpha[0]}"' if alpha else '') + '/>'
                   for offset, color, *alpha in stops)
    return f'<{tag} id="{name}" {axis}>{body}</{tag}>'


def path(d, attrs=""):
    return f'<path d="{d}" {attrs}/>'


def curve(t):
    """A closed trefoil in 3D. Project orthographically with a slight roll."""
    x, y = sin(t)+2*sin(2*t), cos(t)-2*cos(2*t)
    a = -.22
    return (CX + 72*(x*cos(a)-y*sin(a)), CY + 57*(x*sin(a)+y*cos(a)), 85*sin(3*t))


def frame(t):
    x, y, z = curve(t)
    dx, dy, dz = (b-a for a, b in zip(curve(t-.001), curve(t+.001)))
    length = hypot(dx, dy)
    # Screen normal and the projected binormal of the swept tube.
    nx, ny = -dy/length, dx/length
    slope = dz/hypot(length, dz)
    return (x, y, z, nx, ny, -ny*slope, nx*slope)


def surface(f, angle):
    x, y, _, nx, ny, bx, by = f
    return point(x+RADIUS*(nx*cos(angle)+bx*sin(angle)),
                 y+RADIUS*(ny*cos(angle)+by*sin(angle)))


def mesh():
    """Paint the far half of each lobe first. Only the three crossings overlap."""
    dt = 2*pi/STEPS
    faces, wires, gradients = [], [], []
    for lobe in (1, 3, 5, 0, 2, 4):
        start, end = lobe*STEPS//6, (lobe+1)*STEPS//6
        rings = [frame(i*dt) for i in range(start,end+1)]
        outline = [surface(f,0) for f in rings]+[surface(f,pi) for f in reversed(rings)]
        wires.append(path('M'+'L'.join(outline)+'Z',
                          'fill="#091732" fill-opacity=".94" stroke="#96efff" stroke-width="1.25"'))
        lines, nodes = [], []
        for j in range(1,12):
            lines.append("M"+"L".join(surface(f,j*pi/12) for f in rings))
        for f in rings[:-1:4]:
            lines.append("M"+"L".join(surface(f,j*pi/20) for j in range(21)))
            for j in range(2,12,3):
                nodes.append('M'+surface(f,j*pi/12)+'h.1')
        wires.append(path(''.join(lines),'fill="none" stroke="#65d9ff" stroke-width="1" stroke-opacity=".73"'))
        wires.append(path(''.join(nodes),'stroke="#d7ffff" stroke-width="2.8" stroke-linecap="round"'))
        for i in range(start,end):
            t = (i+.5)*dt
            x, y, z, nx, ny, _, _ = frame(t)
            # Widen joins to eliminate transparent seams between gradient patches.
            a, b = frame(t-.72*dt), frame(t+.72*dt)
            outline = 'M'+'L'.join(surface(f, u) for f,u in ((a,0),(b,0),(b,pi),(a,pi)))+'Z'
            axis = (f'gradientUnits="userSpaceOnUse" x1="{number(x+nx*RADIUS)}" y1="{number(y+ny*RADIUS)}" '
                    f'x2="{number(x-nx*RADIUS)}" y2="{number(y-ny*RADIUS)}"')
            gradients.append(gradient(f"s{i}", metal(t, z, nx, ny), axis))
            faces.append(path(outline, f'fill="url(#s{i})"'))
        # A narrow reflection moves along the highlight, behind any nearer lobe.
        ridge = []
        for x, y, _, nx, ny, _, _ in rings:
            offset = RADIUS*(1-2*(highlight(atan2(ny,nx)) + 1.7)/100)
            ridge.append(point(x+offset*nx, y+offset*ny))
        line = 'M'+'L'.join(ridge)
        attrs = 'fill="none" stroke-linecap="round" stroke="#e1faff"'
        faces.append(path(line, attrs + ' stroke-width="1.15" opacity=".46"'))
        faces.append(path(line, attrs + f' class="ray" pathLength="600" stroke-width="2" '
                          f'stroke-dasharray="42 3558" style="animation-delay:{lobe-6}s"'))
    return gradients, faces, wires


def blend(a, b, amount):
    mix = max(0, min(amount, 1))
    return ''.join(f'{round(int(a[i:i+2],16)*(1-mix)+int(b[i:i+2],16)*mix):02x}' for i in (0,2,4))


def highlight(theta):
    """Position of the reflected strip light as a percentage of tube diameter."""
    return 68 + 13*sin(theta-1)


def metal(t, z, nx, ny):
    """Bands of reflected studio light along each cross section."""
    theta = atan2(ny,nx)
    light = .5+.5*cos(theta+2.2)
    hue = .5+.5*sin(2*t+.9)
    base = blend("0059dc", "7e42ec", hue)
    accent = blend("09deff", "ce94ff", hue)
    hot = blend("6ff9ff", "ff8759", .5+.5*sin(3*t-1))
    shade = .20*(1-z/85)
    p = 17+9*sin(theta+.6)
    q = highlight(theta)
    stops = [(0,"f4ffff"), (2,accent), (5,base), (p-3,hot), (p,"ffffff"),
             (p+7,accent), (p+19,base), (q-12,"13174d"), (q-3,"03031b"),
             (q,hot),(q+2,"fcffff"),(q+9,base),(92,"171438"),(98,accent),(100,"deffff")]
    return [(number(o),blend(c,"09092c",shade+.19*(1-light) if 2<o<97 else shade*.5))
            for o,c in stops]


# Fixed outlines keep kerning and particle paths independent of installed fonts.
GLYPHS = {
    'A': (78, 'M0 82L30 0H50L80 82H61L55 64H24L18 82ZM29 49H50L40 18Z'),
    'g': (65, 'M46 21H63V76C63 97 50 106 31 106C16 106 5 100 2 88L19 85C21 90 25 93 32 93C42 93 46 88 46 78V73C42 78 36 81 28 81C11 81 0 68 0 51C0 33 11 20 28 20C36 20 43 23 46 28ZM17 51C17 61 23 67 32 67C41 67 47 61 47 51C47 41 41 34 32 34C23 34 17 41 17 51Z'),
    'e': (62, 'M61 56H17C18 66 24 70 32 70C39 70 42 68 45 63L60 67C55 78 45 84 31 84C12 84 0 71 0 52C0 33 13 20 31 20C50 20 61 33 61 52ZM17 45H44C43 37 38 33 31 33C24 33 19 37 17 45Z'),
    'n': (61, 'M2 21H19V30C23 23 30 20 39 20C52 20 60 29 60 44V82H43V48C43 39 39 35 32 35C24 35 19 41 19 50V82H2Z'),
    't': (43, 'M9 5H26V21H42V35H26V60C26 67 29 69 35 69L42 68V82Q38 84 31 84C16 84 9 77 9 62V35H0V21H9Z'),
    'R': (71, 'M4 0H38C57 0 68 10 68 27C68 39 62 48 51 52L71 82H50L33 55H22V82H4ZM22 15V40H37C46 40 50 36 50 27C50 19 45 15 37 15Z'),
    'd': (66, 'M47 -3H64V82H47V75C43 81 36 84 28 84C12 84 0 71 0 52C0 33 12 20 28 20C36 20 43 23 47 29ZM17 52C17 62 23 69 32 69C41 69 47 62 47 52C47 42 41 35 32 35C23 35 17 42 17 52Z'),
    'r': (43, 'M2 21H19V32Q25 18 43 21V38Q19 35 19 56V82H2Z'),
}


def wordmark(plain=False):
    letters, x = [], 0
    for index, letter in enumerate("AgentRender"):
        advance, glyph = GLYPHS[letter]
        fill = '#f6f9ff' if index < len("Agent") else 'url(#ice)'
        paint = '' if plain else f'fill="{fill}" '
        transform = f'translate(68 166) scale(1.04) translate({x})'
        letters.append(path(glyph, paint + f'fill-rule="evenodd" clip-rule="evenodd" transform="{transform}"'))
        x += advance + (2 if letter == 'A' else 4)
    return ''.join(letters)


def light_field(rng):
    """A perspective floor, long grazing rays and motes with three depths of parallax."""
    objects = []
    floor = []
    for k in range(-28, 20):
        floor.append(f'M{1040+k*9} 371l{k*74} 123')
    for y in (380, 384, 390, 398, 410, 428, 453, 487):
        floor.append(f'M0 {y}H1440')
    objects.append(path(''.join(floor), 'fill="none" stroke="url(#floor)" stroke-width=".9"'))
    for index, (color, size) in enumerate((("99acff",1), ("8eeaff",1.8), ("ffcca6",2.5))):
        dust, streaks = [], []
        for _ in range(235//(index+1)):
            x, y = rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT)
            if 42 < x < 820 and 65 < y < 350:
                continue
            dust.append(f'M{point(x,y)}h.1')
            if x > 830 and rng.random() < .14:
                length = rng.uniform(8,50)
                streaks.append(f'M{point(x,y)}l{point(length,-length*.42)}')
        objects.append(f'<g class="drift d{index}" stroke="#{color}" stroke-linecap="round">')
        objects.append(path("".join(dust),f'stroke-width="{size}" opacity=".64"'))
        objects.append(path("".join(streaks),'stroke-width="1" opacity=".32"'))
        objects.append('</g>')
    return objects


def sparkle(x, y, size, delay):
    return f"""<g transform="translate({x} {y}) scale({size})">
<g class="glint" style="animation-delay:{delay}s">
<circle r="46" fill="url(#glow)"/>
<path d="M-43 0Q-2 -1 0 -3Q2 -1 43 0Q2 1 0 3Q-2 1 -43 0" fill="#b2faff"/>
<path d="M0 -18Q.8 -.6 6 0Q.8 .6 0 18Q-.8 .6 -6 0Q-.8 -.6 0 -18" fill="white"/>
</g></g>"""


def scan(rng):
    # Both the clipping plane and the light sheet move in the same skewed frame.
    result = ['<g transform="translate(38) skewX(-9)"><g class="wipe beam">',
              '<ellipse cx="1200" cy="242" rx="24" ry="224" fill="url(#flare)"/>',
              '<rect x="1199" width="2" height="480" fill="url(#beam)"/>']
    for j, color in enumerate(("c4fdff", "77b4ff", "fff2bf")):
        dots = []
        for _ in range(38):
            x = rng.gauss(1200,18)
            y = rng.uniform(70,400)
            dots.append(f'M{point(x,y)}h.1')
        result.append(path(''.join(dots), f'class="dust d{j}" stroke="#{color}" stroke-width="{1+j*.6}" stroke-linecap="round"'))
    result.append('</g></g>')
    return result


def title_effect():
    """Reuse the vector contours as particle destinations without any font rasterizer."""
    result = ['<g class="title">', wordmark(), '</g>']
    colors = ("#ffc796", "#63daff", "#e0fffe")
    for j in range(5):
        result.append(f'<g class="gather g{j}" opacity="0" stroke-dasharray=".35 17.65" '
                      f'stroke-dashoffset="{number(3.6*j)}" stroke-width="{number(1.3+.3*j)}" stroke-linecap="round">'
                      f'<use href="#letters" fill="none" stroke="{colors[j%3]}"/></g>')
    result.append('<g clip-path="url(#type)"><path class="sheen" d="M-160 140H40L-32 300H-232Z" fill="url(#shine)"/></g>')
    return result


STYLE = """
.gather,.ray{opacity:0}
@media (prefers-reduced-motion:no-preference){
  .wipe{animation:render 12s ease-in-out infinite}
  .beam{animation:render 12s ease-in-out infinite,shutter 12s ease-in-out infinite}
  .ray{animation:trace 6s linear infinite;opacity:.9}
  #knot{animation:float 8s ease-in-out infinite}
  .glint{animation:star 5s ease-in-out infinite}
  .drift,.dust{animation:rise 8s ease-in-out infinite alternate}
  .d1{animation-duration:5s;animation-delay:-2s}
  .d2{animation-duration:3s;animation-delay:-1s}
  .title{animation:focus 2s ease-out both}
  .sheen{animation:shine 12s ease-in-out infinite}
  .gather{animation:form 1.5s cubic-bezier(.2,.65,.3,1) both}
  .g0{transform:translate(170px,108px)}
  .g1{transform:translate(124px,-76px);animation-delay:.1s}
  .g2{transform:translate(280px,38px);animation-delay:.22s}
  .g3{transform:translate(-70px,125px);animation-delay:.3s}
  .g4{transform:translate(240px,-68px);animation-delay:.4s}
}
@keyframes render{
  0%,100%{transform:translateX(0)}
  17%,34%{transform:translateX(280px)}
  56%,60%{transform:translateX(-356px)}
  84%,92%{transform:translateX(0)}
}
@keyframes trace{from{stroke-dashoffset:0}to{stroke-dashoffset:-3600}}
@keyframes shutter{0%,9%,42%,51%,67%,100%{opacity:1}15%,34%,55%,60%{opacity:0}}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
@keyframes star{0%,100%{opacity:.15}48%{opacity:.32}55%{opacity:1}70%{opacity:.4}}
@keyframes rise{from{transform:translate(-6px,6px);opacity:.4}to{transform:translate(12px,-14px);opacity:.95}}
@keyframes form{0%{opacity:0}28%{opacity:.66}78%{transform:translate(0,0);opacity:.96}100%{transform:translate(0,0);opacity:0}}
@keyframes focus{from{opacity:.68}to{opacity:1}}
@keyframes shine{0%,8%{transform:translateX(0)}24%,100%{transform:translateX(1080px)}}
"""


def artwork():
    rng = Random(20261230)
    defs = ['<clipPath id="canvas"><rect width="1440" height="480" rx="26"/></clipPath>',
            '<clipPath id="reveal"><path class="wipe" d="M-200 -10H1239.6L1160.4 490H-200Z"/></clipPath>',
            '<g id="letters">'+wordmark(True)+'</g>',
            '<clipPath id="type">'+wordmark(True)+'</clipPath>',
            gradient("floor", [(0,"182547",0),(44,"3268ad",.26),(76,"4babff",.43),(100,"b175ff",.13)]),
            gradient("flare", [(0,"daffff",.85),(11,"67f9ff",.45),(100,"00aaff",0)],radial=True),
            gradient("beam", [(0,"7fefff",0),(18,"aeffff",.5),(53,"ffffff"),(90,"89feff",.6),(100,"d3ffff",0)],'x2="0" y2="1"'),
            gradient("glow", [(0,"eaffff"),(10,"abeaff",.48),(60,"25cdfc",.09),(100,"09cbff",0)],radial=True),
            gradient("shine", [(0,"ffffff",0),(50,"ffffff",.72),(100,"ffffff",0)]),
            gradient("ice", [(0,"d0ffff"), (47,"6be5ff"), (100,"659bff")], 'x2=".25" y2="1"'),
            gradient("night", [(0,"050815"),(50,"09122b"),(100,"09091f")], 'x2="1" y2=".35"'),
            gradient("blue", [(0,"0a79da",.48),(100,"083070",0)],radial=True),
            gradient("violet", [(0,"632ded",.46),(100,"4e1897",0)],radial=True),
            gradient("pool", [(0,"51eaff",.75),(35,"2081fe",.34),(100,"0f83f9",0)], radial=True)]
    sky = ['<rect width="1440" height="480" fill="url(#night)"/>',
           '<ellipse cx="1240" cy="295" rx="500" ry="340" fill="url(#violet)"/>',
           '<ellipse cx="1000" cy="205" rx="480" ry="380" fill="url(#blue)"/>',
           '<ellipse cx="1065" cy="454" rx="340" ry="24" fill="url(#pool)"/>']
    sky.extend(light_field(rng))
    front = title_effect() + ['''
<g font-family="Arial, Helvetica, DejaVu Sans, sans-serif">
  <text x="72" y="335" fill="#bdd1ef" font-size="32" letter-spacing=".6">3D rendering for AI agents</text>
  <g transform="translate(74 87)">
    <path fill="#c2faff" d="M0 8L18 0L36 8L18 16Z"/>
    <path fill="#58dffc" d="M0 16L5 14L18 20L31 14L36 16L18 24Z"/>
    <path fill="#778eff" d="M0 24L5 22L18 28L31 22L36 24L18 32Z"/>
    <text x="56" y="24" font-size="20" font-weight="bold" fill="#d3e5fa" letter-spacing="3.4">BLENDER + UNREAL ENGINE</text>
  </g>
</g>''']
    front.extend([sparkle(859,144,.65,-1), sparkle(1298,103,.44,-3), sparkle(611,418,.38,-3.7)])
    return defs, sky, front, scan(rng)


def generate():
    gradients, faces, wires = mesh()
    defs, sky, front, beam = artwork()
    defs.extend(gradients)
    return '\n'.join([
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="480" viewBox="0 0 1440 480" role="img" aria-labelledby="title desc">',
        '<title id="title">AgentRender</title>',
        '<desc id="desc">Light gathers into the AgentRender wordmark as a wireframe trefoil resolves into polished metal. 3D rendering for AI agents in Blender and Unreal Engine.</desc>',
        '<defs>', *defs, '</defs>', f'<style>{STYLE}</style>',
        '<g clip-path="url(#canvas)">', *sky,
        '<g id="knot"><g id="wire">', *wires, '</g>',
        '<g id="material" clip-path="url(#reveal)">', *faces,
        sparkle(1018,44,.88,-2.5), sparkle(979,389,.85,-4.4), '</g>',
        *beam, '</g>',
        *front, '</g></svg>', ''])


if __name__ == "__main__":
    BANNER.write_text(generate(), encoding="utf-8")
    print(f"Wrote {BANNER.name} ({BANNER.stat().st_size:,} bytes)")
