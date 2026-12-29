"""Export the unsplit time axis from the checked per-DC balances."""
from .zoom_profit import DIR, NAME, STYLE, ARMS, verified, chart, plt, PdfPages, pymupdf, np
from PIL import Image

def main():
    with PdfPages(DIR/'operating_profit_continuous.pdf') as doc:
        for ds in NAME:
            data,err=verified(ds)
            fig=chart(ds,data,split=False)
            ax,=fig.axes
            # Use a single scale and distinguish the arrival cutoff only at the tick.
            ax.set_title('')
            for patch in list(ax.patches):
                patch.remove()
            for line in list(ax.lines):
                if line.get_label() not in data.rename(columns={k:STYLE[k][0] for k in ARMS}):
                    line.remove()
            for label in ax.get_xticklabels():
                if label.get_text()=='168':
                    label.set_fontweight('bold')
            fig.texts[1].set_y(.914)
            assert len(ax.lines)==7 and len(fig.axes)==1
            for k,line in zip(ARMS,ax.lines):
                assert line.get_label()==STYLE[k][0]
                np.testing.assert_array_equal(line.get_xdata(),data.index)
                np.testing.assert_array_equal(line.get_ydata(),data[k])
            out=DIR/(ds+'_per_dc_continuous.png')
            fig.savefig(out,dpi=300)
            fig.savefig('/tmp/arena_continuous_'+ds+'.png',dpi=91)
            doc.savefig(fig)
            plt.close(fig)
            with Image.open(out) as im:
                assert min(im.info['dpi'])>299
                im.verify()
            print(ds, len(data),err,out)
    with pymupdf.open(DIR/'operating_profit_continuous.pdf') as pdf:
        assert len(pdf)==2
        for page in pdf:
            assert all(STYLE[a][0] in page.get_text() for a in ARMS)
if __name__=='__main__':main()
