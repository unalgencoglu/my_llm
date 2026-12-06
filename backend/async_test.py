import asyncio, time

async def bekle(isim):
    print(f"{isim} başladı")
    await asyncio.sleep(2)
    print(f"{isim} bitti")
    
async def ana():
    await asyncio.gather(
        bekle("Ali"),
        bekle("Ayşe"),
        bekle("Can"),
    )
    
baslangic = time.perf_counter()
asyncio.run(ana())
print(f"Toplam: {time.perf_counter() - baslangic:.1f} sn")