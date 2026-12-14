"""Page layout pieces shared by every page."""
import streamlit as st
import theme

GITHUB = "https://github.com/nouromry"
REPO = "https://github.com/nouromry/retention-analytics"


def page(title: str, icon: str) -> None:
    st.set_page_config(page_title=f"{title} · Olist retention", page_icon=icon, layout="wide")
    st.markdown(
        f"""<style>
        .block-container {{max-width: 1200px; padding-top: 2.2rem;}}
        .so-what {{font-size: 1.22rem; line-height: 1.5; color: {theme.TEXT};
                   border-left: 4px solid {theme.ACCENT}; padding: 0.3rem 0 0.3rem 0.9rem;
                   margin: 0.2rem 0 1.4rem 0;}}
        [data-testid="stMetricValue"] {{font-size: 1.7rem;}}
        </style>""",
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.markdown("### About this project")
        st.markdown(
            "Customer revenue & retention analytics on 100,000 real orders of Olist, a "
            "Brazilian marketplace (2016-2018).\n\n"
            f"Built by **Nour Omri** · [GitHub]({GITHUB}) · [Code]({REPO})\n\n"
            "Data: [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/"
            "brazilian-ecommerce), released by Olist under CC BY-NC-SA 4.0."
        )
    st.title(title)


def so_what(text: str) -> None:
    """The main finding of the page, in one sentence."""
    st.markdown(f'<div class="so-what">{text}</div>', unsafe_allow_html=True)


def chart(fig, caption: str) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(caption)


def table(df) -> None:
    """A static table whose long texts wrap (st.dataframe would cut them)."""
    def cell(v) -> str:
        return str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(map(cell, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in df.itertuples(index=False)]
    st.markdown("\n".join(lines))


def explain(term: str, text: str) -> None:
    with st.expander(f"What is {term}?"):
        st.markdown(text)
