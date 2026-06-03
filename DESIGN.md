---
name: FaceAttend Design System
colors:
  surface: '#f9f9ff'
  surface-dim: '#d3daef'
  surface-bright: '#f9f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f1f3ff'
  surface-container: '#e9edff'
  surface-container-high: '#e1e8fd'
  surface-container-highest: '#dce2f7'
  on-surface: '#141b2b'
  on-surface-variant: '#464555'
  inverse-surface: '#293040'
  inverse-on-surface: '#edf0ff'
  outline: '#777587'
  outline-variant: '#c7c4d8'
  surface-tint: '#4d44e3'
  primary: '#3525cd'
  on-primary: '#ffffff'
  primary-container: '#4f46e5'
  on-primary-container: '#dad7ff'
  inverse-primary: '#c3c0ff'
  secondary: '#006c4a'
  on-secondary: '#ffffff'
  secondary-container: '#82f5c1'
  on-secondary-container: '#00714e'
  tertiary: '#3130c0'
  on-tertiary: '#ffffff'
  tertiary-container: '#4b4dd8'
  on-tertiary-container: '#d9d8ff'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#e2dfff'
  primary-fixed-dim: '#c3c0ff'
  on-primary-fixed: '#0f0069'
  on-primary-fixed-variant: '#3323cc'
  secondary-fixed: '#85f8c4'
  secondary-fixed-dim: '#68dba9'
  on-secondary-fixed: '#002114'
  on-secondary-fixed-variant: '#005137'
  tertiary-fixed: '#e1e0ff'
  tertiary-fixed-dim: '#c0c1ff'
  on-tertiary-fixed: '#07006c'
  on-tertiary-fixed-variant: '#2f2ebe'
  background: '#f9f9ff'
  on-background: '#141b2b'
  surface-variant: '#dce2f7'
typography:
  display:
    fontFamily: Inter
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  headline-sm:
    fontFamily: Inter
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  label-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
    letterSpacing: 0.05em
  label-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  base: 8px
  container-padding: 32px
  gutter: 24px
  card-gap: 24px
  section-margin: 48px
---

## Brand & Style
The design system is engineered for clinical precision and academic reliability. It facilitates high-stakes data management—university attendance—where accuracy and ease of use are paramount. The aesthetic is rooted in **Corporate Modernism** and **Minimalism**, prioritizing content over decoration to reduce cognitive load for administrators and faculty.

The personality is professional, objective, and authoritative. By utilizing a "clinical academic" approach, the interface feels like a sophisticated tool rather than a social platform. High whitespace, rigid alignment, and a complete absence of gradients ensure that the AI-driven data remains the focal point.

## Colors
The palette is dominated by a purposeful **Deep Indigo** primary, signifying intelligence and institutional trust. **Emerald Green** is reserved strictly for success states, such as verified face matches or completed attendance records.

The interface relies on a "Soft Gray" page background to provide enough contrast for the "White Card" containers to appear elevated without the need for heavy shadows. Text utilizes a deep charcoal neutral (#111827) to ensure WCAG AAA compliance and maximum legibility against white backgrounds.

## Typography
This design system utilizes **Inter** exclusively to achieve a systematic, utilitarian feel. The hierarchy is strictly enforced through weight and scale. Headlines use slightly tighter letter spacing and semi-bold weights to appear grounded. 

Body text is optimized for density; `body-sm` (14px) is the workhorse for data tables and sidebar navigation, while `body-md` (16px) is used for standard reading layouts. Labels are occasionally transformed to uppercase with increased letter spacing to differentiate metadata from primary content.

## Layout & Spacing
The layout follows a **12-column fixed grid** on desktop, centered within the viewport. A base unit of 8px dictates all padding and margins to ensure mathematical harmony.

- **Desktop (1440px+):** 12 columns, 24px gutters, 32px page margins.
- **Tablet (768px - 1439px):** 8 columns, 16px gutters, 24px page margins.
- **Mobile (Below 768px):** 4 columns, 12px gutters, 16px page margins.

Generous internal padding within cards (minimum 24px) prevents the "clinical" look from feeling cramped, maintaining a sense of breathability even when displaying complex attendance data.

## Elevation & Depth
In line with the clinical SaaS aesthetic, this design system avoids traditional drop shadows. Instead, it employs **Tonal Layering** and **Low-Contrast Outlines**.

Hierarchy is established by placing white cards (`#FFFFFF`) on top of the soft gray background (`#F9FAFB`). Each card is defined by a subtle 1px border (`#E5E7EB`). When an element requires focus or interaction (like a hover state), the border color may shift to the Primary Indigo at a low opacity, or a very soft, diffused ambient shadow (4px blur, 5% opacity) may be applied to indicate temporary elevation.

## Shapes
The shape language is disciplined and consistent. A standard **8px (0.5rem)** radius is applied to all primary containers, buttons, and input fields. This moderate roundedness softens the clinical edge without veering into a casual or "bubbly" aesthetic. 

Profile pills and status indicators may use the `rounded-full` (pill-shaped) property to distinguish them from functional UI components like cards or buttons.

## Components

### Top Navigation Bar
A fixed-position white bar with a 1px bottom border. It features a camera-icon logo on the far left, followed by text links (Dashboard, Register, Attendance, Reports, Settings). On the far right, a **Profile Pill** contains a small user avatar and their name, wrapped in a light gray border.

### Dashboard Widgets
Cards that display high-level metrics (e.g., "Daily Attendance Rate"). These include a `label-sm` title, a `headline-md` value, and a small sparkline or status indicator in the corner.

### Data Tables
Tables are clean with no vertical borders. Header rows use a light gray background (`#F3F4F6`) and `label-md` typography. Rows feature a subtle hover state (background change to `#F9FAFB`) and 1px horizontal dividers.

### Camera Feed Containers
A specialized UI element for facial recognition. The container has a dark background (to contrast the video) with an 8px radius. An "Active" status indicator (Emerald Green) and a scanning overlay graphic are positioned as absolute elements within the frame.

### Buttons & Inputs
- **Primary Button:** Solid Indigo background, white text, 8px radius, bold weight.
- **Secondary Button:** White background, 1px gray border, Indigo text.
- **Input Fields:** 1px border, 12px horizontal padding, 8px radius. Focus state uses a 2px Indigo ring.