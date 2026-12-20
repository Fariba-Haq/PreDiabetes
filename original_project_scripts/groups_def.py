D=sys.argv[1]
def load(s):
    return pd.concat([pd.read_csv(f"{D}/{n}_{s}.csv",index_col=0) for n in ["Sociodemographic","Health status","Diet","Other lifestyle behaviors","outcomes_label"]],axis=1)
df=pd.concat([load("9916"),load("1618")]); y=df.pop("preDM2").values
C=set(df.columns); pick=lambda p:[c for c in df.columns if any(c==x or c.startswith(x+"_") for x in p)]
G={
 "prof":pick(["RIDAGEYR","RIAGENDR","BMXHT","BMXWT","BMIcat","PAminWk"]),
 "tape":pick(["BMXWAIST"]),
 "race":pick(["RaceEth"]),
 "life":pick(["ScreenTime","Smk5Days","HHSmk","HHSmkNum","PLimit"]),
 "hx":pick(["hypten","HTChol","HealthCond","HUQ020","HUQ090","MCQ010","MCQ053","MCQ092","AgeAsthma","StillAsthma","Rx30Days","OvntPT","RoutineHCplace","TypeHCplace","TimesHCLastYr"]),
 "ses":pick(["DMDCITZN","DMDHRGND","CountBorn","NatAcc","EducGrp","HHRAge","HHREdu","HHSizCat","FamIncC","FamPIRCat","LangAcc","AccScore","FdInHH","FdInCH","FdInAD","FdStmp","WIC","Hager2Q","HOD050","HOQ065","HIns4","InSchool","Pesticide"]),
 "diet":pick(["GTot","GRefine","GWhole","VTot","VDrkGr","VRedOrTot","VRedOr","VTomato","VStarchTot","VStarchPot","VStarchOth","VOther","Legume","FTot","FCitMlB","FOther","DTot","DMilk","DYogurt","DCheese","PTot","Pmps","PMeat","PFrank","POrgan","PPoult","PFishLow","PFishHigh","PEgg","PSoy","PNut","Oils","SolidFat","AddSugars","Alcohol"]),
 "meals":pick(["MealsOut","SchBkfst","SchLunch","NwkLunch","NwkBkfast","Milk30Days","SchMeal","NwkMeals","MilkType"]),
}
